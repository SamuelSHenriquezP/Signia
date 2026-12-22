package com.signia.signia

import android.Manifest
import android.content.ContentValues
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.provider.MediaStore
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.EventChannel
import io.flutter.plugin.common.MethodChannel
import java.io.File
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

class MainActivity : FlutterActivity() {
    companion object {
        private const val CAMERA_PERMISSION_REQUEST = 1001
        private const val AUDIO_PERMISSION_REQUEST = 1002
        private const val CHANNEL_CAMERA = "com.signia/camera"
        private const val CHANNEL_HOLISTIC_STREAM = "com.signia/holistic_stream"
        private const val CHANNEL_TFLITE = "com.signia/tflite"
        private const val CHANNEL_TTS = "com.signia/tts"
        private const val CHANNEL_STT = "com.signia/stt"
        private const val VIEW_CAMERA_PREVIEW = "com.signia/camera_preview"
        private const val VIEW_AVATAR_3D = "com.signia/avatar_3d_view"
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private val mlExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    private val isPredicting = AtomicBoolean(false)

    private lateinit var ttsHandler: NativeTtsHandler
    private lateinit var sttHandler: NativeSttHandler
    private lateinit var tfliteInterpreter: SignTfliteInterpreter
    private lateinit var cameraController: CameraHolisticController
    private val pendingCameraPermissionResults = mutableListOf<MethodChannel.Result>()
    private val pendingAudioPermissionResults = mutableListOf<MethodChannel.Result>()

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)

        ttsHandler = NativeTtsHandler(this)
        sttHandler = NativeSttHandler(this)
        tfliteInterpreter = SignTfliteInterpreter(this)
        cameraController = CameraHolisticController(this, this)

        flutterEngine.platformViewsController.registry.registerViewFactory(
            VIEW_CAMERA_PREVIEW,
            cameraController.createPreviewViewFactory()
        )
        flutterEngine.platformViewsController.registry.registerViewFactory(
            VIEW_AVATAR_3D,
            AvatarWebViewFactory(flutterEngine.dartExecutor.binaryMessenger)
        )

        EventChannel(flutterEngine.dartExecutor.binaryMessenger, CHANNEL_HOLISTIC_STREAM)
            .setStreamHandler(cameraController)

        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, CHANNEL_CAMERA)
            .setMethodCallHandler { call, result ->
                when (call.method) {
                    "hasCameraPermission" -> {
                        val granted = ContextCompat.checkSelfPermission(
                            this,
                            Manifest.permission.CAMERA
                        ) == PackageManager.PERMISSION_GRANTED
                        result.success(granted)
                    }

                    "requestCameraPermission" -> {
                        val granted = ContextCompat.checkSelfPermission(
                            this,
                            Manifest.permission.CAMERA
                        ) == PackageManager.PERMISSION_GRANTED
                        if (granted) {
                            result.success(true)
                        } else {
                            val shouldRequest = pendingCameraPermissionResults.isEmpty()
                            pendingCameraPermissionResults.add(result)
                            if (shouldRequest) {
                                ActivityCompat.requestPermissions(
                                    this,
                                    arrayOf(Manifest.permission.CAMERA),
                                    CAMERA_PERMISSION_REQUEST
                                )
                            }
                        }
                    }

                    "startCamera" -> {
                        val front = call.argument<Boolean>("isFrontCamera") ?: true
                        cameraController.startCamera(front) { ok, err ->
                            if (ok) {
                                result.success(true)
                            } else {
                                result.error("CAMERA_ERROR", err ?: "Failed to start camera", null)
                            }
                        }
                    }

                    "stopCamera" -> {
                        cameraController.stopCamera()
                        result.success(true)
                    }

                    "switchCamera" -> {
                        cameraController.switchCamera { ok, err ->
                            if (ok) {
                                result.success(true)
                            } else {
                                result.error("CAMERA_ERROR", err ?: "Failed to switch camera", null)
                            }
                        }
                    }

                    "setCaptureFullFace" -> {
                        val enabled = call.argument<Boolean>("enabled") ?: false
                        cameraController.setCaptureFullFace(enabled)
                        result.success(true)
                    }

                    "exportFileToDownloads" -> {
                        val sourcePath = call.argument<String>("sourcePath")
                        val fileName = call.argument<String>("fileName")
                        if (sourcePath.isNullOrBlank() || fileName.isNullOrBlank()) {
                            result.error("INVALID_ARGS", "Missing sourcePath or fileName", null)
                            return@setMethodCallHandler
                        }
                        try {
                            val srcFile = File(sourcePath)
                            if (!srcFile.exists()) {
                                result.error("NOT_FOUND", "Source file not found", null)
                                return@setMethodCallHandler
                            }
                            val savedLocation = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                                val resolver = contentResolver
                                val values = ContentValues().apply {
                                    put(MediaStore.Downloads.DISPLAY_NAME, fileName)
                                    put(MediaStore.Downloads.MIME_TYPE, "application/x-ndjson")
                                    put(
                                        MediaStore.Downloads.RELATIVE_PATH,
                                        Environment.DIRECTORY_DOWNLOADS + "/Signia"
                                    )
                                }
                                val uri = resolver.insert(
                                    MediaStore.Downloads.EXTERNAL_CONTENT_URI,
                                    values
                                ) ?: throw IllegalStateException("MediaStore insert returned null")
                                resolver.openOutputStream(uri)?.use { out ->
                                    srcFile.inputStream().use { inp -> inp.copyTo(out) }
                                }
                                "Descargas/Signia/$fileName"
                            } else {
                                @Suppress("DEPRECATION")
                                val dlDir = File(
                                    Environment.getExternalStoragePublicDirectory(
                                        Environment.DIRECTORY_DOWNLOADS
                                    ),
                                    "Signia"
                                )
                                dlDir.mkdirs()
                                val dst = File(dlDir, fileName)
                                srcFile.copyTo(dst, overwrite = true)
                                dst.absolutePath
                            }
                            result.success(savedLocation)
                        } catch (e: Throwable) {
                            result.error("EXPORT_ERROR", e.message ?: e.toString(), null)
                        }
                    }

                    "shareFile" -> {
                        val sourcePath = call.argument<String>("sourcePath")
                        val subject = call.argument<String>("subject") ?: "Signia datos de entrenamiento LSC"
                        if (sourcePath.isNullOrBlank()) {
                            result.error("INVALID_ARGS", "Missing sourcePath", null)
                            return@setMethodCallHandler
                        }
                        try {
                            val srcFile = File(sourcePath)
                            if (!srcFile.exists()) {
                                result.error("NOT_FOUND", "Source file not found", null)
                                return@setMethodCallHandler
                            }
                            // Copy into cacheDir so FileProvider always has clean read permission
                            val shareFile = File(cacheDir, srcFile.name)
                            srcFile.copyTo(shareFile, overwrite = true)
                            val uri = FileProvider.getUriForFile(
                                this,
                                "${applicationContext.packageName}.fileprovider",
                                shareFile
                            )
                            val shareIntent = Intent(Intent.ACTION_SEND).apply {
                                type = "text/plain"
                                putExtra(Intent.EXTRA_STREAM, uri)
                                putExtra(Intent.EXTRA_SUBJECT, subject)
                                putExtra(
                                    Intent.EXTRA_TEXT,
                                    "Muestras reales de señas LSC para auto-reentrenar Signia (${srcFile.name})"
                                )
                                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                            }
                            startActivity(Intent.createChooser(shareIntent, "Enviar datos a desarrollo"))
                            result.success(true)
                        } catch (e: Throwable) {
                            result.error("SHARE_ERROR", e.message ?: e.toString(), null)
                        }
                    }

                    else -> result.notImplemented()
                }
            }

        // All TFLite loading & inference executes on mlExecutor (NEVER blocks UI main thread!)
        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, CHANNEL_TFLITE)
            .setMethodCallHandler { call, result ->
                when (call.method) {
                    "loadModel" -> {
                        val assetPath = call.argument<String>("assetPath")
                            ?: "flutter_assets/assets/ml/model.tflite"
                        mlExecutor.execute {
                            try {
                                val res = tfliteInterpreter.loadModel(assetPath)
                                mainHandler.post { result.success(res) }
                            } catch (e: Throwable) {
                                mainHandler.post {
                                    result.error("TFLITE_LOAD_ERROR", e.message, null)
                                }
                            }
                        }
                    }

                    "predict" -> {
                        val inputBytes = call.argument<ByteArray>("inputBytes")
                        val inputFloats = call.argument<FloatArray>("input")
                        val seqLen = call.argument<Int>("seqLen") ?: 48
                        val featDim = call.argument<Int>("featDim") ?: 509
                        if (inputBytes == null && inputFloats == null) {
                            result.error("INVALID_INPUT", "Missing inputBytes/input", null)
                            return@setMethodCallHandler
                        }
                        if (!isPredicting.compareAndSet(false, true)) {
                            result.error("TFLITE_BUSY", "Inference already in progress", null)
                            return@setMethodCallHandler
                        }
                        mlExecutor.execute {
                            try {
                                val res = if (inputBytes != null) {
                                    tfliteInterpreter.predictBytes(inputBytes, seqLen, featDim)
                                } else {
                                    tfliteInterpreter.predict(inputFloats!!, seqLen, featDim)
                                }
                                mainHandler.post { result.success(res) }
                            } catch (e: Throwable) {
                                mainHandler.post {
                                    result.error("TFLITE_INFER_ERROR", e.message ?: e.toString(), null)
                                }
                            } finally {
                                isPredicting.set(false)
                            }
                        }
                    }

                    "close" -> {
                        mlExecutor.execute {
                            tfliteInterpreter.close()
                            mainHandler.post { result.success(true) }
                        }
                    }

                    else -> result.notImplemented()
                }
            }

        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, CHANNEL_TTS)
            .setMethodCallHandler { call, result ->
                when (call.method) {
                    "speak" -> {
                        val text = call.argument<String>("text") ?: ""
                        val flush = call.argument<Boolean>("flush") ?: true
                        result.success(ttsHandler.speak(text, flush))
                    }

                    "stop" -> {
                        ttsHandler.stop()
                        result.success(true)
                    }

                    "setSpeechRate" -> {
                        val rate = (call.argument<Double>("rate") ?: 1.0).toFloat()
                        ttsHandler.setSpeechRate(rate)
                        result.success(true)
                    }

                    "getStatus" -> {
                        result.success(ttsHandler.getStatus())
                    }

                    "openTtsSettings" -> {
                        try {
                            val intent = Intent("com.android.settings.TTS_SETTINGS").apply {
                                flags = Intent.FLAG_ACTIVITY_NEW_TASK
                            }
                            startActivity(intent)
                            result.success(true)
                        } catch (e: Exception) {
                            result.success(false)
                        }
                    }

                    else -> result.notImplemented()
                }
            }

        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, CHANNEL_STT)
            .setMethodCallHandler { call, result ->
                when (call.method) {
                    "hasAudioPermission" -> {
                        val granted = ContextCompat.checkSelfPermission(
                            this,
                            Manifest.permission.RECORD_AUDIO
                        ) == PackageManager.PERMISSION_GRANTED
                        result.success(granted)
                    }

                    "requestAudioPermission" -> {
                        val granted = ContextCompat.checkSelfPermission(
                            this,
                            Manifest.permission.RECORD_AUDIO
                        ) == PackageManager.PERMISSION_GRANTED
                        if (granted) {
                            result.success(true)
                        } else {
                            val shouldRequest = pendingAudioPermissionResults.isEmpty()
                            pendingAudioPermissionResults.add(result)
                            if (shouldRequest) {
                                ActivityCompat.requestPermissions(
                                    this,
                                    arrayOf(Manifest.permission.RECORD_AUDIO),
                                    AUDIO_PERMISSION_REQUEST
                                )
                            }
                        }
                    }

                    "startListening" -> {
                        sttHandler.startListening { text, error ->
                            if (error != null) {
                                result.error("STT_ERROR", error, null)
                            } else {
                                result.success(text)
                            }
                        }
                    }

                    "stopListening" -> {
                        sttHandler.stopListening()
                        result.success(true)
                    }

                    else -> result.notImplemented()
                }
            }
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == CAMERA_PERMISSION_REQUEST) {
            val granted = grantResults.isNotEmpty() &&
                grantResults[0] == PackageManager.PERMISSION_GRANTED
            val callbacks = pendingCameraPermissionResults.toList()
            pendingCameraPermissionResults.clear()
            callbacks.forEach { it.success(granted) }
        } else if (requestCode == AUDIO_PERMISSION_REQUEST) {
            val granted = grantResults.isNotEmpty() &&
                grantResults[0] == PackageManager.PERMISSION_GRANTED
            val callbacks = pendingAudioPermissionResults.toList()
            pendingAudioPermissionResults.clear()
            callbacks.forEach { it.success(granted) }
        }
    }

    override fun onPause() {
        super.onPause()
        if (::ttsHandler.isInitialized) {
            ttsHandler.stop()
        }
        if (::sttHandler.isInitialized) {
            sttHandler.stopListening()
        }
    }

    override fun onDestroy() {
        val camCallbacks = pendingCameraPermissionResults.toList()
        pendingCameraPermissionResults.clear()
        camCallbacks.forEach { it.success(false) }

        val audCallbacks = pendingAudioPermissionResults.toList()
        pendingAudioPermissionResults.clear()
        audCallbacks.forEach { it.success(false) }

        if (::cameraController.isInitialized) {
            cameraController.release()
        }
        if (::tfliteInterpreter.isInitialized) {
            mlExecutor.execute { tfliteInterpreter.close() }
        }
        mlExecutor.shutdown()
        if (::ttsHandler.isInitialized) {
            ttsHandler.shutdown()
        }
        if (::sttHandler.isInitialized) {
            sttHandler.shutdown()
        }
        super.onDestroy()
    }
}
