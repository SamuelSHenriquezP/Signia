package com.signia.signia

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Color
import android.os.Handler
import android.os.Looper
import android.view.View
import android.webkit.JavascriptInterface
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebSettings
import android.webkit.WebView
import android.webkit.WebViewClient
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.MethodChannel
import io.flutter.plugin.common.StandardMessageCodec
import io.flutter.plugin.platform.PlatformView
import io.flutter.plugin.platform.PlatformViewFactory
import java.io.ByteArrayInputStream

/**
 * Registers a hardware-accelerated offline Android WebView hosting the
 * Three.js + @pixiv/three-vrm 3D humanoid avatar directly from
 * `flutter_assets/assets/avatar/` via a local virtual origin
 * (`https://signia.local/`), avoiding file:// CORS restrictions with zero
 * network access required.
 */
class AvatarWebViewFactory(
    private val messenger: BinaryMessenger
) : PlatformViewFactory(StandardMessageCodec.INSTANCE) {

    override fun create(context: Context, viewId: Int, args: Any?): PlatformView {
        @Suppress("UNCHECKED_CAST")
        val params = args as? Map<String, Any?> ?: emptyMap()
        return AvatarWebViewPlatformView(context, messenger, viewId, params)
    }
}

@SuppressLint("SetJavaScriptEnabled")
private class AvatarWebViewPlatformView(
    private val context: Context,
    messenger: BinaryMessenger,
    viewId: Int,
    params: Map<String, Any?>
) : PlatformView {

    private val mainHandler = Handler(Looper.getMainLooper())
    private val channel = MethodChannel(messenger, "com.signia/avatar_3d_$viewId")
    private val webView: WebView = WebView(context)
    private var disposed = false
    @Volatile
    private var isReady = false

    private val initialDark = (params["isDark"] as? Boolean) ?: false
    private val initialMirror = (params["isMirror"] as? Boolean) ?: false

    init {
        webView.setBackgroundColor(Color.TRANSPARENT)
        webView.setLayerType(View.LAYER_TYPE_HARDWARE, null)
        webView.overScrollMode = View.OVER_SCROLL_NEVER

        webView.settings.apply {
            javaScriptEnabled = true
            domStorageEnabled = true
            allowFileAccess = false
            allowContentAccess = false
            cacheMode = WebSettings.LOAD_NO_CACHE
            mediaPlaybackRequiresUserGesture = false
        }

        webView.addJavascriptInterface(
            object {
                @JavascriptInterface
                fun onReady() {
                    isReady = true
                    mainHandler.post {
                        if (disposed) return@post
                        evalJs(
                            "window.SigniaAvatar && window.SigniaAvatar.setTheme($initialDark);" +
                                "window.SigniaAvatar && window.SigniaAvatar.setMirror($initialMirror);"
                        )
                        channel.invokeMethod("onReady", null)
                    }
                }
            },
            "SigniaBridge"
        )

        webView.webViewClient = object : WebViewClient() {
            override fun shouldInterceptRequest(
                view: WebView?,
                request: WebResourceRequest?
            ): WebResourceResponse? {
                val uri = request?.url ?: return emptyNotFound()
                if (uri.host != "signia.local") {
                    return emptyNotFound()
                }
                val rawPath = (uri.path ?: "/index.html").removePrefix("/")
                val cleanPath = if (rawPath.isEmpty()) "index.html" else rawPath
                if (cleanPath.contains("..")) {
                    return emptyNotFound()
                }
                val assetPath = "flutter_assets/assets/avatar/$cleanPath"
                return try {
                    val stream = context.assets.open(assetPath)
                    val (mime, encoding) = mimeForPath(cleanPath)
                    val headers = mapOf(
                        "Access-Control-Allow-Origin" to "*",
                        "Cache-Control" to "no-store"
                    )
                    WebResourceResponse(mime, encoding, 200, "OK", headers, stream)
                } catch (_: Exception) {
                    emptyNotFound()
                }
            }
        }

        channel.setMethodCallHandler { call, result ->
            if (disposed) {
                result.success(false)
                return@setMethodCallHandler
            }
            when (call.method) {
                "pingReady" -> {
                    result.success(isReady)
                }

                "setPose" -> {
                    val poseJson = call.argument<String>("poseJson")
                    if (poseJson != null) {
                        evalJs("window.SigniaAvatar && window.SigniaAvatar.setPose($poseJson);")
                    }
                    result.success(true)
                }

                "setOrbit" -> {
                    val yaw = call.argument<Double>("yaw") ?: 0.0
                    val pitch = call.argument<Double>("pitch") ?: 0.05
                    evalJs("window.SigniaAvatar && window.SigniaAvatar.setOrbit($yaw, $pitch);")
                    result.success(true)
                }

                "setFraming" -> {
                    val mode = if (call.argument<String>("mode") == "upper") "upper" else "full"
                    evalJs("window.SigniaAvatar && window.SigniaAvatar.setFraming('$mode');")
                    result.success(true)
                }

                "setMirror" -> {
                    val mirror = call.argument<Boolean>("isMirror") ?: false
                    evalJs("window.SigniaAvatar && window.SigniaAvatar.setMirror($mirror);")
                    result.success(true)
                }

                "setTheme" -> {
                    val dark = call.argument<Boolean>("isDark") ?: false
                    evalJs("window.SigniaAvatar && window.SigniaAvatar.setTheme($dark);")
                    result.success(true)
                }

                else -> result.notImplemented()
            }
        }

        webView.loadUrl("https://signia.local/index.html")
    }

    private fun evalJs(script: String) {
        mainHandler.post {
            if (!disposed) {
                webView.evaluateJavascript(script, null)
            }
        }
    }

    private fun mimeForPath(path: String): Pair<String, String?> {
        return when {
            path.endsWith(".html", ignoreCase = true) -> "text/html" to "UTF-8"
            path.endsWith(".js", ignoreCase = true) -> "application/javascript" to "UTF-8"
            path.endsWith(".css", ignoreCase = true) -> "text/css" to "UTF-8"
            path.endsWith(".json", ignoreCase = true) -> "application/json" to "UTF-8"
            path.endsWith(".vrm", ignoreCase = true) -> "model/gltf-binary" to null
            path.endsWith(".glb", ignoreCase = true) -> "model/gltf-binary" to null
            path.endsWith(".png", ignoreCase = true) -> "image/png" to null
            else -> "application/octet-stream" to null
        }
    }

    private fun emptyNotFound(): WebResourceResponse {
        return WebResourceResponse(
            "text/plain",
            "UTF-8",
            404,
            "Not Found",
            mapOf("Access-Control-Allow-Origin" to "*"),
            ByteArrayInputStream(ByteArray(0))
        )
    }

    override fun getView(): View = webView

    override fun dispose() {
        if (disposed) return
        disposed = true
        channel.setMethodCallHandler(null)
        mainHandler.post {
            webView.stopLoading()
            webView.removeJavascriptInterface("SigniaBridge")
            webView.loadUrl("about:blank")
            webView.destroy()
        }
    }
}
