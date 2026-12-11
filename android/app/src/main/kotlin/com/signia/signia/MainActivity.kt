package com.signia.signia

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Handler
import android.os.Looper
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.EventChannel
import io.flutter.plugin.common.MethodChannel
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : FlutterActivity() {
    companion object {
        private const val CAMERA_PERMISSION_REQUEST = 1001
        private const val CHANNEL_CAMERA = "com.signia/camera"
        private const val CHANNEL_HOLISTIC_STREAM = "com.signia/holistic_stream"
        private const val CHANNEL_TFLITE = "com.signia/tflite"
        private const val CHANNEL_TTS = "com.signia/tts"
        private const val VIEW_CAMERA_PREVIEW = "com.signia/camera_preview"
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private val mlExecutor: ExecutorService = Executors.newSingleThreadExecutor()

    private lateinit var ttsHandler: NativeTtsHandler
    private lateinit var tfliteInterpreter: SignTfliteInterpreter
    private lateinit var cameraController: CameraHolisticController
    private var pendingPermissionResult: MethodChannel.Result? = null

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)

        ttsHandler = NativeTtsHandler(this)
        tfliteInterpreter = SignTfliteInterpreter(this)
        cameraController = CameraHolisticController(this, this)

        flutterEngine.platformViewsController.registry.registerViewFactory(
            VIEW_CAMERA_PREVIEW,
            cameraController.createPreviewViewFactory()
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
                            pendingPermissionResult = result
                            ActivityCompat.requestPermissions(
                                this,
                                arrayOf(Manifest.permission.CAMERA),
                                CAMERA_PERMISSION_REQUEST
                            )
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
                        val input = call.argument<FloatArray>("input")
                        val seqLen = call.argument<Int>("seqLen") ?: 48
                        val featDim = call.argument<Int>("featDim") ?: 509
                        if (input == null) {
                            result.error("INVALID_INPUT", "Missing FloatArray input", null)
                            return@setMethodCallHandler
                        }
                        mlExecutor.execute {
                            try {
                                val res = tfliteInterpreter.predict(input, seqLen, featDim)
                                mainHandler.post { result.success(res) }
                            } catch (e: Throwable) {
                                mainHandler.post {
                                    result.error("TFLITE_INFER_ERROR", e.message, null)
                                }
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
            pendingPermissionResult?.success(granted)
            pendingPermissionResult = null
        }
    }

    override fun onPause() {
        super.onPause()
        if (::ttsHandler.isInitialized) {
            ttsHandler.stop()
        }
    }

    override fun onDestroy() {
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
        super.onDestroy()
    }
}
