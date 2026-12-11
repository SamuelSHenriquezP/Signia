package com.signia.signia

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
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
import com.google.mediapipe.tasks.vision.holisticlandmarker.HolisticLandmarker
import com.google.mediapipe.tasks.vision.holisticlandmarker.HolisticLandmarkerResult
import io.flutter.plugin.common.EventChannel
import io.flutter.plugin.common.StandardMessageCodec
import io.flutter.plugin.platform.PlatformView
import io.flutter.plugin.platform.PlatformViewFactory
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * CameraX + MediaPipe HolisticLandmarker (LIVE_STREAM) controller.
 *
 * Uses YUV_420_888 with STRATEGY_KEEP_ONLY_LATEST and deferred conversion only when the
 * landmarker is idle, rotating sensor frames to vertical portraitUp without horizontal mirroring
 * so anatomical left/right coordinates remain true for the ML pipeline.
 */
class CameraHolisticController(
    private val context: Context,
    private val lifecycleOwner: LifecycleOwner
) : EventChannel.StreamHandler {

    companion object {
        private const val TAG = "SigniaHolistic"
        private const val MODEL_ASSET = "holistic_landmarker.task"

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
    private val isProcessing = AtomicBoolean(false)

    private var previewView: PreviewView? = null
    private var cameraProvider: ProcessCameraProvider? = null
    private var holisticLandmarker: HolisticLandmarker? = null
    private var eventSink: EventChannel.EventSink? = null

    @Volatile
    private var isFrontCamera: Boolean = true

    @Volatile
    private var captureFullFace: Boolean = false

    @Volatile
    private var lastFrameWidth: Int = 480

    @Volatile
    private var lastFrameHeight: Int = 640

    @Volatile
    private var lastTimestampMs: Long = 0L

    fun createPreviewViewFactory(): PlatformViewFactory {
        return object : PlatformViewFactory(StandardMessageCodec.INSTANCE) {
            override fun create(ctx: Context, viewId: Int, args: Any?): PlatformView {
                val pv = PreviewView(ctx).apply {
                    implementationMode = PreviewView.ImplementationMode.COMPATIBLE
                    scaleType = PreviewView.ScaleType.FILL_CENTER
                }
                previewView = pv
                return object : PlatformView {
                    override fun getView(): View = pv
                    override fun dispose() {
                        if (previewView === pv) {
                            previewView = null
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
        isFrontCamera = front
        ensureLandmarker()

        val providerFuture = ProcessCameraProvider.getInstance(context)
        providerFuture.addListener({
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
        startCamera(isFrontCamera, onDone)
    }

    fun stopCamera() {
        mainHandler.post {
            try {
                cameraProvider?.unbindAll()
            } catch (e: Exception) {
                Log.w(TAG, "Error stopping camera: ${e.message}")
            }
        }
    }

    private fun ensureLandmarker() {
        if (holisticLandmarker != null) return
        // Prefer GPU delegate for higher FPS, falling back seamlessly to CPU.
        val delegates = listOf(Delegate.GPU, Delegate.CPU)
        for (delegate in delegates) {
            try {
                val baseOptions = BaseOptions.builder()
                    .setModelAssetPath(MODEL_ASSET)
                    .setDelegate(delegate)
                    .build()

                val options = HolisticLandmarker.HolisticLandmarkerOptions.builder()
                    .setBaseOptions(baseOptions)
                    .setRunningMode(RunningMode.LIVE_STREAM)
                    .setMinFaceDetectionConfidence(0.5f)
                    .setMinFacePresenceConfidence(0.5f)
                    .setMinPoseDetectionConfidence(0.5f)
                    .setMinPosePresenceConfidence(0.5f)
                    .setMinHandLandmarksConfidence(0.5f)
                    .setResultListener { result, inputImage ->
                        handleHolisticResult(result, inputImage)
                    }
                    .setErrorListener { error ->
                        isProcessing.set(false)
                        Log.e(TAG, "MediaPipe Holistic error: ${error.message}")
                    }
                    .build()

                holisticLandmarker = HolisticLandmarker.createFromOptions(context, options)
                Log.i(TAG, "HolisticLandmarker initialized in LIVE_STREAM mode (delegate=$delegate)")
                return
            } catch (e: Exception) {
                Log.w(TAG, "HolisticLandmarker init failed on $delegate: ${e.message}")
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

        val analysis = ImageAnalysis.Builder()
            .setTargetResolution(Size(480, 640))
            .setTargetRotation(Surface.ROTATION_0)
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_YUV_420_888)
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
        if (landmarker == null || !isProcessing.compareAndSet(false, true)) {
            imageProxy.close()
            return
        }

        try {
            val rotationDegrees = imageProxy.imageInfo.rotationDegrees
            // Deferred YUV_420_888 -> Bitmap conversion only for the processed frame.
            val rawBitmap = imageProxy.toBitmap()
            val uprightBitmap = rotateBitmapToPortrait(rawBitmap, rotationDegrees)
            if (uprightBitmap !== rawBitmap) {
                rawBitmap.recycle()
            }

            lastFrameWidth = uprightBitmap.width
            lastFrameHeight = uprightBitmap.height

            val nowMs = SystemClock.uptimeMillis()
            val tsMs = if (nowMs <= lastTimestampMs) lastTimestampMs + 1 else nowMs
            lastTimestampMs = tsMs

            val mpImage = BitmapImageBuilder(uprightBitmap).build()
            landmarker.detectAsync(mpImage, tsMs)
        } catch (e: Exception) {
            isProcessing.set(false)
            Log.w(TAG, "Frame analysis skipped: ${e.message}")
        } finally {
            imageProxy.close()
        }
    }

    private fun rotateBitmapToPortrait(source: Bitmap, rotationDegrees: Int): Bitmap {
        if (rotationDegrees == 0) return source
        val matrix = Matrix().apply {
            postRotate(rotationDegrees.toFloat())
        }
        return Bitmap.createBitmap(source, 0, 0, source.width, source.height, matrix, true)
    }

    private fun handleHolisticResult(result: HolisticLandmarkerResult, inputImage: MPImage) {
        isProcessing.set(false)
        val sink = eventSink ?: return

        val poseList = result.poseLandmarks()
        val faceList = result.faceLandmarks()
        val leftHandList = result.leftHandLandmarks()
        val rightHandList = result.rightHandLandmarks()

        val payload = HashMap<String, Any>(10)
        payload["timestampMs"] = result.timestampMs()
        payload["frameWidth"] = inputImage.width
        payload["frameHeight"] = inputImage.height
        payload["isFrontCamera"] = isFrontCamera
        payload["pose"] = packPose(poseList)
        payload["face"] = packFaceSubset(faceList)
        payload["leftHand"] = packXYZ(leftHandList)
        payload["rightHand"] = packXYZ(rightHandList)
        if (captureFullFace && faceList.isNotEmpty()) {
            payload["faceFull"] = packXYZ(faceList.take(468))
        }

        mainHandler.post {
            eventSink?.success(payload)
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
        stopCamera()
        try {
            holisticLandmarker?.close()
        } catch (e: Exception) {
            Log.w(TAG, "Error closing HolisticLandmarker: ${e.message}")
        } finally {
            holisticLandmarker = null
        }
        analysisExecutor.shutdownNow()
    }
}
