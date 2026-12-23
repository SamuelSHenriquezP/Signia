package com.signia.signia

import android.content.Context
import android.graphics.Bitmap
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import android.util.Size
import android.view.Surface
import android.view.View
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.framework.image.MPImage
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import com.google.mediapipe.tasks.vision.holisticlandmarker.HolisticLandmarker
import com.google.mediapipe.tasks.vision.holisticlandmarker.HolisticLandmarkerResult
import io.flutter.plugin.common.EventChannel
import io.flutter.plugin.common.StandardMessageCodec
import io.flutter.plugin.platform.PlatformView
import io.flutter.plugin.platform.PlatformViewFactory
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

// CameraX drops stale frames while VIDEO inference runs on the single analysis worker.
class CameraHolisticController(
    private val context: Context,
    private val lifecycleOwner: LifecycleOwner
) : EventChannel.StreamHandler {

    companion object {
        private const val TAG = "SigniaHolistic"
        private const val MODEL_ASSET = "holistic_landmarker.task"
        private const val HAND_FALLBACK_ASSET = "hand_landmarker.task"
        private const val MIN_FRAME_INTERVAL_MS = 30L // ~33 FPS cap for millisecond-accurate natural motion capture

        // Ordered face oval from the same mesh. Keep it separate from the ML input.
        private val FACE_OVAL = intArrayOf(
            10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
            397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
            172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109
        )

        // Exact 52-point semantic RNM Face Mesh subset (shared with Dart and Python).
        val FACE_SUBSET_INDICES = intArrayOf(
            // Left eyebrow (5)
            70, 63, 105, 66, 107,
            // Right eyebrow (5)
            336, 296, 334, 293, 300,
            // Left eye (6)
            33, 160, 158, 133, 153, 144,
            // Right eye (6)
            362, 385, 387, 263, 373, 380,
            // Nose (6)
            168, 6, 197, 1, 98, 327,
            // Outer lips (10)
            61, 40, 37, 0, 267, 270, 291, 314, 17, 84,
            // Inner lips (6)
            78, 81, 13, 311, 308, 14,
            // Contour / forehead / chin / cheeks (8)
            10, 152, 234, 454, 172, 397, 50, 280
        )
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private val analysisExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    private var consecutiveFailures = 0
    private var lastFallbackMs = -1000L
    private var lastRecoveredHandMs = -1000L
    private var nextBodyProbeMs = 0L
    private var reusableBitmap: Bitmap? = null
    private val isInitializingLandmarker = AtomicBoolean(false)
    private val isReleased = AtomicBoolean(false)

    private var previewView: PreviewView? = null
    private var cameraProvider: ProcessCameraProvider? = null
    @Volatile
    private var holisticLandmarker: HolisticLandmarker? = null
    @Volatile
    private var fallbackHandLandmarker: HandLandmarker? = null
    @Volatile
    private var eventSink: EventChannel.EventSink? = null

    @Volatile
    private var isFrontCamera: Boolean = true

    @Volatile
    private var isCameraStarted: Boolean = false

    @Volatile
    private var captureFullFace: Boolean = false

    @Volatile
    private var lastTimestampMs: Long = 0L

    @Volatile
    private var lastSubmittedMs: Long = 0L

    fun createPreviewViewFactory(): PlatformViewFactory {
        return object : PlatformViewFactory(StandardMessageCodec.INSTANCE) {
            override fun create(ctx: Context, viewId: Int, args: Any?): PlatformView {
                val pv = PreviewView(ctx).apply {
                    implementationMode = PreviewView.ImplementationMode.COMPATIBLE
                    scaleType = PreviewView.ScaleType.FILL_CENTER
                }
                previewView = pv
                // If startCamera() ran before the PlatformView finished mounting, bind now.
                if (isCameraStarted && cameraProvider != null) {
                    mainHandler.post {
                        cameraProvider?.let { bindUseCases(it) }
                    }
                }
                return object : PlatformView {
                    override fun getView(): View = pv
                    override fun dispose() {
                        if (previewView === pv) {
                            previewView = null
                            if (isCameraStarted && !isReleased.get()) {
                                mainHandler.post {
                                    if (previewView == null && isCameraStarted && !isReleased.get()) {
                                        try {
                                            cameraProvider?.let { bindUseCases(it) }
                                        } catch (e: Exception) {
                                            Log.w(TAG, "Rebind after preview dispose skipped: ${e.message}")
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    override fun onListen(arguments: Any?, events: EventChannel.EventSink?) {
        eventSink = events
    }

    override fun onCancel(arguments: Any?) {
        eventSink = null
    }

    fun setCaptureFullFace(enabled: Boolean) {
        captureFullFace = enabled
    }

    fun startCamera(front: Boolean = isFrontCamera, onStarted: ((Boolean, String?) -> Unit)? = null) {
        if (isReleased.get()) {
            onStarted?.invoke(false, "Controller released")
            return
        }
        isFrontCamera = front
        isCameraStarted = true
        resetTrackingTimers()

        // Initialize MediaPipe Holistic asynchronously on background thread (NEVER block UI thread!)
        ensureLandmarkerAsync()

        val providerFuture = ProcessCameraProvider.getInstance(context)
        providerFuture.addListener({
            if (isReleased.get()) return@addListener
            try {
                val provider = providerFuture.get()
                cameraProvider = provider
                bindUseCases(provider)
                onStarted?.invoke(true, null)
            } catch (e: Exception) {
                Log.e(TAG, "Failed to start CameraX: ${e.message}", e)
                onStarted?.invoke(false, e.message)
            }
        }, ContextCompat.getMainExecutor(context))
    }

    fun switchCamera(onDone: ((Boolean, String?) -> Unit)? = null) {
        isFrontCamera = !isFrontCamera
        resetTrackingTimers()
        startCamera(isFrontCamera, onDone)
    }

    private fun resetTrackingTimers() {
        analysisExecutor.execute {
            nextBodyProbeMs = 0L
            lastFallbackMs = -1000L
            lastRecoveredHandMs = -1000L
            consecutiveFailures = 0
        }
    }

    fun stopCamera() {
        isCameraStarted = false
        mainHandler.post {
            try {
                cameraProvider?.unbindAll()
            } catch (e: Exception) {
                Log.w(TAG, "Error stopping camera: ${e.message}")
            }
        }
    }

    private fun ensureLandmarkerAsync() {
        if ((holisticLandmarker != null && fallbackHandLandmarker != null) || !isInitializingLandmarker.compareAndSet(false, true)) {
            return
        }
        analysisExecutor.execute {
            if (isReleased.get()) {
                isInitializingLandmarker.set(false)
                return@execute
            }
            try {
                if (holisticLandmarker == null) try {
                    // CPU delegate is rock-solid across all Android devices and avoids native GPU crashes
                    // when coexisting with Flutter's Impeller/Skia rendering surface.
                    val baseOptions = BaseOptions.builder()
                        .setModelAssetPath(MODEL_ASSET)
                        .setDelegate(Delegate.CPU)
                        .build()

                    val options = HolisticLandmarker.HolisticLandmarkerOptions.builder()
                        .setBaseOptions(baseOptions)
                        .setRunningMode(RunningMode.VIDEO)
                        .setMinFaceDetectionConfidence(0.28f)
                        .setMinFacePresenceConfidence(0.28f)
                        .setMinPoseDetectionConfidence(0.28f)
                        .setMinPosePresenceConfidence(0.28f)
                        .setMinHandLandmarksConfidence(0.28f)
                        .build()

                    holisticLandmarker = HolisticLandmarker.createFromOptions(context, options)
                    Log.i(TAG, "HolisticLandmarker initialized cleanly on background thread (CPU)")
                } catch (e: Throwable) {
                    Log.w(TAG, "Body tracking unavailable, using hands", e)
                }

                // Independent HandLandmarker fallback for close-up selfie framing when
                // shoulders/elbows are offscreen and HolisticLandmarker drops hand ROIs.
                if (fallbackHandLandmarker == null) try {
                    val handBase = BaseOptions.builder()
                        .setModelAssetPath(HAND_FALLBACK_ASSET)
                        .setDelegate(Delegate.CPU)
                        .build()
                    val handOpts = HandLandmarker.HandLandmarkerOptions.builder()
                        .setBaseOptions(handBase)
                        .setRunningMode(RunningMode.VIDEO)
                        .setNumHands(2)
                        .setMinHandDetectionConfidence(0.25f)
                        .setMinHandPresenceConfidence(0.25f)
                        .build()
                    fallbackHandLandmarker = HandLandmarker.createFromOptions(context, handOpts)
                    Log.i(TAG, "Fallback HandLandmarker initialized cleanly for close-up tracking")
                } catch (he: Throwable) {
                    Log.w(TAG, "Optional HandLandmarker fallback unavailable: ${he.message}")
                }
                if (holisticLandmarker == null && fallbackHandLandmarker == null) {
                    reportError("No se pudo iniciar el detector de movimiento")
                }
            } finally {
                isInitializingLandmarker.set(false)
            }
        }
    }

    private fun bindUseCases(provider: ProcessCameraProvider) {
        val pv = previewView
        provider.unbindAll()

        val selector = if (isFrontCamera) {
            CameraSelector.DEFAULT_FRONT_CAMERA
        } else {
            CameraSelector.DEFAULT_BACK_CAMERA
        }

        val preview = Preview.Builder()
            .setTargetRotation(Surface.ROTATION_0)
            .build()
        if (pv != null) {
            preview.setSurfaceProvider(pv.surfaceProvider)
        }

        // 480x640 analysis resolution gives crisp close-up face, eyes, lips & hand landmarks
        val analysis = ImageAnalysis.Builder()
            .setTargetResolution(Size(480, 640))
            .setTargetRotation(Surface.ROTATION_0)
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            // Let CameraX convert and rotate once, on its native image pipeline.
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
            .setOutputImageRotationEnabled(true)
            .build()

        analysis.setAnalyzer(analysisExecutor) { imageProxy ->
            analyzeFrame(imageProxy)
        }

        if (pv != null) {
            provider.bindToLifecycle(lifecycleOwner, selector, preview, analysis)
        } else {
            provider.bindToLifecycle(lifecycleOwner, selector, analysis)
        }
    }

    private fun analyzeFrame(imageProxy: ImageProxy) {
        val landmarker = holisticLandmarker
        val nowMs = SystemClock.uptimeMillis()
        if (isReleased.get() ||
            (landmarker == null && fallbackHandLandmarker == null) ||
            !isCameraStarted || eventSink == null ||
            (nowMs - lastSubmittedMs) < MIN_FRAME_INTERVAL_MS
        ) {
            imageProxy.close()
            return
        }

        try {
            lastSubmittedMs = nowMs
            val tsMs = if (nowMs <= lastTimestampMs) lastTimestampMs + 1 else nowMs
            lastTimestampMs = tsMs

            val bitmap = copyProxyToReusableBitmap(imageProxy)
            val mpImage = BitmapImageBuilder(bitmap).build()
            try {
                // A failed body pass must not discard a usable frame. Keep the
                // body-probe skip short (<= 60 ms, 1-2 frames) so face/pose
                // gap-fill never expires and shoulder normalization never jumps.
                val handDetector = fallbackHandLandmarker
                val result = if (landmarker != null && tsMs >= nextBodyProbeMs) {
                    try {
                        landmarker.detectForVideo(mpImage, tsMs)
                    } catch (e: Exception) {
                        if (handDetector == null) throw e
                        Log.w(TAG, "Retrying with hand detector", e)
                        null
                    }
                } else null
                handleHolisticResult(result, mpImage, tsMs)
                if (tsMs >= nextBodyProbeMs && handDetector != null &&
                    result?.poseLandmarks().isNullOrEmpty() &&
                    result?.faceLandmarks().isNullOrEmpty() &&
                    lastRecoveredHandMs == tsMs
                ) {
                    nextBodyProbeMs = tsMs + 60L
                }
                consecutiveFailures = 0
            } finally {
                mpImage.close()
            }
        } catch (e: Throwable) {
            if (++consecutiveFailures == 3) reportError("No se pudo analizar la imagen")
            Log.w(TAG, "Frame analysis skipped: ${e.message}")
        } finally {
            imageProxy.close()
        }
    }

    private fun copyProxyToReusableBitmap(imageProxy: ImageProxy): Bitmap {
        val plane = imageProxy.planes.firstOrNull()
        val width = imageProxy.width
        val height = imageProxy.height
        if (plane != null && plane.pixelStride == 4 && plane.rowStride == width * 4) {
            val bmp = reusableBitmap?.takeIf {
                !it.isRecycled && it.width == width && it.height == height
            } ?: Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).also {
                reusableBitmap?.recycle()
                reusableBitmap = it
            }
            val buf = plane.buffer
            buf.rewind()
            bmp.copyPixelsFromBuffer(buf)
            return bmp
        }
        return imageProxy.toBitmap()
    }

    private fun reportError(message: String) {
        mainHandler.post {
            if (isCameraStarted && !isReleased.get()) {
                eventSink?.error("TRACKING_ERROR", message, null)
            }
        }
    }

    private fun handleHolisticResult(
        result: HolisticLandmarkerResult?, inputImage: MPImage, timestampMs: Long
    ) {
        if (isReleased.get() || !isCameraStarted || eventSink == null) return

        val poseList = result?.poseLandmarks().orEmpty()
        val faceList = result?.faceLandmarks().orEmpty()
        var leftHandList = result?.leftHandLandmarks().orEmpty()
        var rightHandList = result?.rightHandLandmarks().orEmpty()

        // Identify left vs right strictly by finger/palm anatomy (HandLandmarker
        // finger/palm handedness + 3D finger-flexion/thumb chirality), NOT by
        // screen X location, so a hand crossing to the opposite side keeps its
        // true anatomical identity.
        val aspect = inputImage.width.toFloat() / inputImage.height.coerceAtLeast(1).toFloat()
        fun dist2(a: NormalizedLandmark, b: NormalizedLandmark): Float {
            val dx = (a.x() - b.x()) * aspect
            val dy = a.y() - b.y()
            return dx * dx + dy * dy
        }
        fun palmSize(hand: List<NormalizedLandmark>): Float {
            if (hand.size < 18) return 0.08f
            return kotlin.math.sqrt(dist2(hand[0], hand[9])).coerceAtLeast(0.03f)
        }
        // 3D anatomical chirality from finger flexion & thumb opposition relative
        // to palm normal cross(indexMcp-wrist, pinkyMcp-wrist).
        // Negative => anatomical LEFT hand; Positive => anatomical RIGHT hand,
        // invariant to camera X/Y position and 3D hand rotation.
        fun fingerChiralityScore(hand: List<NormalizedLandmark>): Float {
            if (hand.size < 21) return 0f
            fun px(i: Int) = hand[i].x() * aspect
            fun py(i: Int) = hand[i].y()
            fun pz(i: Int) = hand[i].z() * aspect
            val ix = px(5) - px(0); val iy = py(5) - py(0); val iz = pz(5) - pz(0)
            val kx = px(17) - px(0); val ky = py(17) - py(0); val kz = pz(17) - pz(0)
            var nx = iy * kz - iz * ky
            var ny = iz * kx - ix * kz
            var nz = ix * ky - iy * kx
            val nLen = kotlin.math.sqrt(nx * nx + ny * ny + nz * nz)
            if (nLen < 1e-5f) return 0f
            nx /= nLen; ny /= nLen; nz /= nLen

            var score = 0f
            var weightSum = 0f
            val fingers = arrayOf(
                intArrayOf(5, 6, 7, 8),
                intArrayOf(9, 10, 11, 12),
                intArrayOf(13, 14, 15, 16),
                intArrayOf(17, 18, 19, 20)
            )
            for (f in fingers) {
                val u1x = px(f[1]) - px(f[0]); val u1y = py(f[1]) - py(f[0]); val u1z = pz(f[1]) - pz(f[0])
                val u2x = px(f[2]) - px(f[1]); val u2y = py(f[2]) - py(f[1]); val u2z = pz(f[2]) - pz(f[1])
                val u3x = px(f[3]) - px(f[2]); val u3y = py(f[3]) - py(f[2]); val u3z = pz(f[3]) - pz(f[2])
                val l1 = kotlin.math.sqrt(u1x * u1x + u1y * u1y + u1z * u1z)
                val l2 = kotlin.math.sqrt(u2x * u2x + u2y * u2y + u2z * u2z)
                val l3 = kotlin.math.sqrt(u3x * u3x + u3y * u3y + u3z * u3z)
                if (l1 > 1e-5f && l2 > 1e-5f) {
                    val bx = u2x / l2 - u1x / l1
                    val by = u2y / l2 - u1y / l1
                    val bz = u2z / l2 - u1z / l1
                    score += bx * nx + by * ny + bz * nz
                    weightSum += 1f
                }
                if (l2 > 1e-5f && l3 > 1e-5f) {
                    val bx = u3x / l3 - u2x / l2
                    val by = u3y / l3 - u2y / l2
                    val bz = u3z / l3 - u2z / l2
                    score += bx * nx + by * ny + bz * nz
                    weightSum += 1f
                }
            }
            val tx = px(4) - px(5); val ty = py(4) - py(5); val tz = pz(4) - pz(5)
            val tLen = kotlin.math.sqrt(tx * tx + ty * ty + tz * tz)
            if (tLen > 1e-5f) {
                score += 0.8f * ((tx * nx + ty * ny + tz * nz) / tLen)
                weightSum += 0.8f
            }
            return if (weightSum > 0f) score / weightSum else 0f
        }
        fun samePhysicalHand(a: List<NormalizedLandmark>, b: List<NormalizedLandmark>): Boolean {
            if (a.size < 21 || b.size < 21) return false
            val avgPalm = (palmSize(a) + palmSize(b)) * 0.5f
            val tol = (avgPalm * 0.45f).coerceIn(0.025f, 0.095f)
            val tol2 = tol * tol
            if (dist2(a[0], b[0]) > tol2) return false
            var matchingKnuckles = 0
            for (k in intArrayOf(5, 9, 17)) {
                if (dist2(a[k], b[k]) <= tol2) matchingKnuckles++
            }
            return matchingKnuckles >= 2
        }

        // Guard against HolisticLandmarker duplicating the exact same hand into both slots.
        if (leftHandList.size >= 21 && rightHandList.size >= 21 &&
            samePhysicalHand(leftHandList, rightHandList)
        ) {
            val chi = fingerChiralityScore(leftHandList)
            val wrist = leftHandList[0]
            val dl = poseList.getOrNull(15)?.takeIf { it.visibility().orElse(0f) > 0.45f }
                ?.let { dist2(it, wrist) } ?: Float.MAX_VALUE
            val dr = poseList.getOrNull(16)?.takeIf { it.visibility().orElse(0f) > 0.45f }
                ?.let { dist2(it, wrist) } ?: Float.MAX_VALUE
            val keepLeft = when {
                kotlin.math.abs(chi) >= 0.06f -> chi < 0f
                dl < dr * 0.8f -> true
                else -> false
            }
            if (keepLeft) rightHandList = emptyList() else leftHandList = emptyList()
        }

        // If HolisticLandmarker placed a lone hand into the wrong slot (e.g. a
        // crossed hand), immediately correct it when 3D finger chirality is strong.
        if (leftHandList.size >= 21 && rightHandList.isEmpty()) {
            if (fingerChiralityScore(leftHandList) > 0.14f) {
                rightHandList = leftHandList
                leftHandList = emptyList()
            }
        } else if (rightHandList.size >= 21 && leftHandList.isEmpty()) {
            if (fingerChiralityScore(rightHandList) < -0.14f) {
                leftHandList = rightHandList
                rightHandList = emptyList()
            }
        }

        val fb = fallbackHandLandmarker
        val missingBoth = leftHandList.isEmpty() && rightHandList.isEmpty()
        fun raised(index: Int) = poseList.getOrNull(index)?.let {
            it.visibility().orElse(1f) > 0.45f && it.y() < 0.78f
        } ?: false
        // Run HandLandmarker immediately when recovering missing hands, AND
        // periodically (every 80ms) even when hands are visible so its finger/palm
        // neural handedness classifier can verify & correct crossed hands!
        val probeInterval = when {
            poseList.isEmpty() -> 0L
            timestampMs - lastRecoveredHandMs < 200 -> 0L
            leftHandList.isEmpty() && raised(15) -> 0L
            rightHandList.isEmpty() && raised(16) -> 0L
            missingBoth -> 85L
            else -> 80L
        }
        if (fb != null && timestampMs - lastFallbackMs >= probeInterval) {
            lastFallbackMs = timestampMs
            try {
                val handRes = fb.detectForVideo(inputImage, timestampMs)
                // Collect each detected hand with its finger/palm handedness & chirality
                data class DetHand(
                    val landmarks: List<NormalizedLandmark>,
                    val isLeft: Boolean,
                    val confidence: Float
                )
                val detections = mutableListOf<DetHand>()
                for ((i, hand) in handRes.landmarks().withIndex()) {
                    val wrist = hand.firstOrNull() ?: continue
                    val cat = handRes.handedness().getOrNull(i)?.firstOrNull()
                    val label = cat?.categoryName()
                    val score = cat?.score() ?: 0f
                    // CameraX analysis is unmirrored; MediaPipe HandLandmarker expects
                    // mirrored selfie input, so "Right" => anatomical Left, "Left" => Right.
                    val labelSaysLeft = when (label) {
                        "Right" -> true
                        "Left" -> false
                        else -> null
                    }
                    val chi = fingerChiralityScore(hand)
                    val chiSaysLeft = when {
                        chi < -0.06f -> true
                        chi > 0.06f -> false
                        else -> null
                    }

                    fun jointDistance2(index: Int, minVis: Float) = poseList.getOrNull(index)
                        ?.takeIf { it.visibility().orElse(0f) > minVis }
                        ?.let { dist2(it, wrist) } ?: Float.MAX_VALUE
                    val dl = jointDistance2(15, 0.45f)
                    val dr = jointDistance2(16, 0.45f)

                    // STRICTLY FINGER/ANATOMY-FIRST (never screen X position!):
                    val isLeft: Boolean
                    val conf: Float
                    when {
                        // 1. Both HandLandmarker finger classifier and 3D finger chirality agree
                        labelSaysLeft != null && chiSaysLeft != null && labelSaysLeft == chiSaysLeft -> {
                            isLeft = labelSaysLeft
                            conf = (score + 0.25f).coerceAtMost(1.0f)
                        }
                        // 2. High-confidence HandLandmarker finger/palm classifier
                        labelSaysLeft != null && score >= 0.68f -> {
                            isLeft = labelSaysLeft
                            conf = score
                        }
                        // 3. Clear 3D finger flexion + thumb chirality
                        chiSaysLeft != null && kotlin.math.abs(chi) >= 0.09f -> {
                            isLeft = chiSaysLeft
                            conf = (0.60f + kotlin.math.abs(chi)).coerceAtMost(0.95f)
                        }
                        // 4. Moderate HandLandmarker handedness
                        labelSaysLeft != null && score >= 0.52f -> {
                            isLeft = labelSaysLeft
                            conf = score
                        }
                        // 5. Fallback only when hand is completely flat/edge-on: attached pose wrist
                        dl < dr -> {
                            isLeft = true
                            conf = 0.45f
                        }
                        else -> {
                            isLeft = false
                            conf = 0.45f
                        }
                    }
                    detections.add(DetHand(hand, isLeft, conf))
                }

                // If two distinct hands got the same label, higher confidence keeps its slot
                // and the other takes the opposite slot.
                if (detections.size == 2 && detections[0].isLeft == detections[1].isLeft &&
                    !samePhysicalHand(detections[0].landmarks, detections[1].landmarks)
                ) {
                    if (detections[0].confidence >= detections[1].confidence) {
                        detections[1] = detections[1].copy(isLeft = !detections[0].isLeft)
                    } else {
                        detections[0] = detections[0].copy(isLeft = !detections[1].isLeft)
                    }
                }

                for (det in detections) {
                    val matchesLeft = samePhysicalHand(leftHandList, det.landmarks)
                    val matchesRight = samePhysicalHand(rightHandList, det.landmarks)
                    if (matchesLeft) {
                        // Correct HolisticLandmarker if finger anatomy confidently says RIGHT
                        if (!det.isLeft && det.confidence >= 0.72f) {
                            if (rightHandList.isEmpty()) {
                                rightHandList = det.landmarks
                                leftHandList = emptyList()
                            } else if (detections.size == 2 &&
                                detections.any { it.isLeft && samePhysicalHand(rightHandList, it.landmarks) }
                            ) {
                                val tmp = leftHandList
                                leftHandList = rightHandList
                                rightHandList = tmp
                            }
                        }
                        continue
                    }
                    if (matchesRight) {
                        // Correct HolisticLandmarker if finger anatomy confidently says LEFT
                        if (det.isLeft && det.confidence >= 0.72f) {
                            if (leftHandList.isEmpty()) {
                                leftHandList = det.landmarks
                                rightHandList = emptyList()
                            } else if (detections.size == 2 &&
                                detections.any { !it.isLeft && samePhysicalHand(leftHandList, it.landmarks) }
                            ) {
                                val tmp = leftHandList
                                leftHandList = rightHandList
                                rightHandList = tmp
                            }
                        }
                        continue
                    }
                    if (det.isLeft && leftHandList.isEmpty()) {
                        leftHandList = det.landmarks
                        lastRecoveredHandMs = timestampMs
                    } else if (!det.isLeft && rightHandList.isEmpty()) {
                        rightHandList = det.landmarks
                        lastRecoveredHandMs = timestampMs
                    }
                }
            } catch (e: Exception) {
                if (result == null) throw e
                Log.w(TAG, "Hand fallback skipped: ${e.message}")
            }
        }

        val payload = HashMap<String, Any>(10)
        payload["timestampMs"] = timestampMs
        payload["frameWidth"] = inputImage.width
        payload["frameHeight"] = inputImage.height
        payload["isFrontCamera"] = isFrontCamera
        payload["pose"] = packPose(poseList)
        payload["face"] = packFaceSubset(faceList)
        if (faceList.size >= 468) {
            payload["faceOval"] = packXYZ(FACE_OVAL.map { faceList[it] })
        }
        payload["leftHand"] = packXYZ(leftHandList)
        payload["rightHand"] = packXYZ(rightHandList)
        if (captureFullFace && faceList.isNotEmpty()) {
            payload["faceFull"] = packXYZ(faceList.take(468))
        }

        mainHandler.post {
            if (!isReleased.get()) {
                try {
                    eventSink?.success(payload)
                } catch (e: Throwable) {
                    Log.w(TAG, "EventSink emit skipped: ${e.message}")
                }
            }
        }
    }

    private fun packPose(landmarks: List<NormalizedLandmark>): FloatArray {
        if (landmarks.isEmpty()) return FloatArray(0)
        val out = FloatArray(landmarks.size * 5)
        for (i in landmarks.indices) {
            val lm = landmarks[i]
            val base = i * 5
            out[base] = lm.x()
            out[base + 1] = lm.y()
            out[base + 2] = lm.z()
            out[base + 3] = lm.visibility().orElse(1.0f)
            out[base + 4] = lm.presence().orElse(1.0f)
        }
        return out
    }

    private fun packFaceSubset(landmarks: List<NormalizedLandmark>): FloatArray {
        if (landmarks.size < 468) return FloatArray(0)
        val out = FloatArray(FACE_SUBSET_INDICES.size * 3)
        for (i in FACE_SUBSET_INDICES.indices) {
            val lm = landmarks[FACE_SUBSET_INDICES[i]]
            val base = i * 3
            out[base] = lm.x()
            out[base + 1] = lm.y()
            out[base + 2] = lm.z()
        }
        return out
    }

    private fun packXYZ(landmarks: List<NormalizedLandmark>): FloatArray {
        if (landmarks.isEmpty()) return FloatArray(0)
        val out = FloatArray(landmarks.size * 3)
        for (i in landmarks.indices) {
            val lm = landmarks[i]
            val base = i * 3
            out[base] = lm.x()
            out[base + 1] = lm.y()
            out[base + 2] = lm.z()
        }
        return out
    }

    fun release() {
        isReleased.set(true)
        stopCamera()
        analysisExecutor.execute {
            try {
                holisticLandmarker?.close()
                fallbackHandLandmarker?.close()
            } catch (e: Exception) {
                Log.w(TAG, "Error closing HolisticLandmarker: ${e.message}")
            } finally {
                holisticLandmarker = null
                fallbackHandLandmarker = null
                reusableBitmap?.recycle()
                reusableBitmap = null
            }
        }
        analysisExecutor.shutdown()
    }
}
