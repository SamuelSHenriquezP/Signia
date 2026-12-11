package com.signia.signia

import android.content.Context
import android.os.Bundle
import android.speech.tts.TextToSpeech
import android.util.Log
import java.util.Locale

/**
 * Offline-first native Android Text-to-Speech handler prioritizing Colombian Spanish (es-CO).
 */
class NativeTtsHandler(context: Context) : TextToSpeech.OnInitListener {
    companion object {
        private const val TAG = "SigniaTts"
    }

    private var tts: TextToSpeech? = TextToSpeech(context.applicationContext, this)
    private var isReady: Boolean = false
    private var activeLocaleTag: String = "es-CO"
    private var speechRate: Float = 1.0f

    override fun onInit(status: Int) {
        if (status != TextToSpeech.SUCCESS) {
            Log.w(TAG, "TextToSpeech init failed with status=$status")
            isReady = false
            return
        }

        val engine = tts ?: return
        val candidates = listOf(
            Locale("es", "CO"),
            Locale("es", "ES"),
            Locale("es")
        )

        var selectedLocale: Locale? = null
        for (locale in candidates) {
            val availability = engine.isLanguageAvailable(locale)
            if (availability >= TextToSpeech.LANG_AVAILABLE) {
                val res = engine.setLanguage(locale)
                if (res != TextToSpeech.LANG_MISSING_DATA && res != TextToSpeech.LANG_NOT_SUPPORTED) {
                    selectedLocale = locale
                    break
                }
            }
        }

        activeLocaleTag = selectedLocale?.toLanguageTag() ?: Locale.getDefault().toLanguageTag()
        engine.setSpeechRate(speechRate)
        isReady = true
        Log.i(TAG, "Offline TTS ready with locale=$activeLocaleTag")
    }

    fun speak(text: String, flush: Boolean = true): Boolean {
        val cleaned = text.trim()
        if (cleaned.isEmpty() || !isReady) return false
        val engine = tts ?: return false

        val params = Bundle().apply {
            putString(TextToSpeech.Engine.KEY_FEATURE_NETWORK_SYNTHESIS, "false")
        }
        val queueMode = if (flush) TextToSpeech.QUEUE_FLUSH else TextToSpeech.QUEUE_ADD
        val utteranceId = "signia_${System.currentTimeMillis()}"
        val result = engine.speak(cleaned, queueMode, params, utteranceId)
        return result == TextToSpeech.SUCCESS
    }

    fun stop() {
        tts?.stop()
    }

    fun setSpeechRate(rate: Float) {
        speechRate = rate.coerceIn(0.5f, 1.8f)
        tts?.setSpeechRate(speechRate)
    }

    fun getStatus(): Map<String, Any> = mapOf(
        "ready" to isReady,
        "locale" to activeLocaleTag,
        "speechRate" to speechRate.toDouble()
    )

    fun shutdown() {
        try {
            tts?.stop()
            tts?.shutdown()
        } catch (e: Exception) {
            Log.w(TAG, "Error shutting down TTS: ${e.message}")
        } finally {
            tts = null
            isReady = false
        }
    }
}
