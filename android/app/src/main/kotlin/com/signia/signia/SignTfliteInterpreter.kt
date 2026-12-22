package com.signia.signia

import android.content.Context
import android.os.SystemClock
import android.util.Log
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

/**
 * Thread-safe native TFLite / LiteRT interpreter accelerated with XNNPACK on CPU.
 * Reuses a single pre-allocated DirectByteBuffer and output buffer to avoid native OOM/GC stalls.
 */
class SignTfliteInterpreter(private val context: Context) {
    companion object {
        private const val TAG = "SigniaTflite"
    }

    private val lock = Any()
    private var interpreter: Interpreter? = null
    private var numClasses: Int = 0
    private var inputSeqLen: Int = 48
    private var inputFeatDim: Int = 509

    // Reusable native buffers (allocated once on loadModel)
    private var reusableInputBuffer: ByteBuffer? = null
    private var reusableOutput: Array<FloatArray>? = null

    fun loadModel(flutterAssetKey: String): Map<String, Any> = synchronized(lock) {
        closeInternal()
        val mappedModel = loadMappedAsset(flutterAssetKey)
        val interp = try {
            val options = Interpreter.Options().apply {
                setNumThreads(2)
                setUseXNNPACK(true)
            }
            Interpreter(mappedModel, options)
        } catch (e: Throwable) {
            Log.w(TAG, "XNNPACK init fallback to standard CPU: ${e.message}")
            val fallbackOpts = Interpreter.Options().apply {
                setNumThreads(2)
                setUseXNNPACK(false)
            }
            Interpreter(mappedModel, fallbackOpts)
        }
        val inShape = interp.getInputTensor(0).shape()
        val outShape = interp.getOutputTensor(0).shape()

        if (inShape.size >= 3) {
            inputSeqLen = inShape[1]
            inputFeatDim = inShape[2]
        }
        numClasses = if (outShape.isNotEmpty()) outShape.last() else 0

        reusableInputBuffer = ByteBuffer
            .allocateDirect(inputSeqLen * inputFeatDim * 4)
            .order(ByteOrder.nativeOrder())
        reusableOutput = Array(1) { FloatArray(numClasses) }
        interpreter = interp

        Log.i(TAG, "Loaded $flutterAssetKey input=${inShape.contentToString()} output=${outShape.contentToString()}")
        mapOf(
            "loaded" to true,
            "seqLen" to inputSeqLen,
            "featureDim" to inputFeatDim,
            "numClasses" to numClasses
        )
    }

    fun predictBytes(rawBytes: ByteArray, seqLen: Int, featDim: Int): Map<String, Any> = synchronized(lock) {
        val interp = interpreter ?: throw IllegalStateException("TFLite model not loaded")
        val expectedBytes = seqLen * featDim * 4
        require(rawBytes.size == expectedBytes) {
            "Expected $expectedBytes bytes ($seqLen x $featDim x 4), got ${rawBytes.size}"
        }

        val inputBuffer = reusableInputBuffer
            ?.takeIf { it.capacity() == expectedBytes }
            ?: ByteBuffer.allocateDirect(expectedBytes).order(ByteOrder.nativeOrder()).also {
                reusableInputBuffer = it
            }

        inputBuffer.rewind()
        inputBuffer.put(rawBytes)
        inputBuffer.rewind()

        val output = reusableOutput
            ?.takeIf { it[0].size == numClasses }
            ?: Array(1) { FloatArray(numClasses) }.also { reusableOutput = it }

        val t0 = SystemClock.elapsedRealtimeNanos()
        interp.run(inputBuffer, output)
        val latencyMs = (SystemClock.elapsedRealtimeNanos() - t0) / 1_000_000.0

        val probs = output[0].map { it.toDouble() }
        mapOf(
            "probabilities" to probs,
            "latencyMs" to latencyMs
        )
    }

    fun predict(flatInput: FloatArray, seqLen: Int, featDim: Int): Map<String, Any> = synchronized(lock) {
        val interp = interpreter ?: throw IllegalStateException("TFLite model not loaded")
        val expectedSize = seqLen * featDim
        require(flatInput.size == expectedSize) {
            "Expected $expectedSize floats ($seqLen x $featDim), got ${flatInput.size}"
        }

        val inputBuffer = reusableInputBuffer
            ?.takeIf { it.capacity() == expectedSize * 4 }
            ?: ByteBuffer.allocateDirect(expectedSize * 4).order(ByteOrder.nativeOrder()).also {
                reusableInputBuffer = it
            }

        inputBuffer.rewind()
        inputBuffer.asFloatBuffer().put(flatInput)
        inputBuffer.rewind()

        val output = reusableOutput
            ?.takeIf { it[0].size == numClasses }
            ?: Array(1) { FloatArray(numClasses) }.also { reusableOutput = it }

        val t0 = SystemClock.elapsedRealtimeNanos()
        interp.run(inputBuffer, output)
        val latencyMs = (SystemClock.elapsedRealtimeNanos() - t0) / 1_000_000.0

        val probs = output[0].map { it.toDouble() }
        mapOf(
            "probabilities" to probs,
            "latencyMs" to latencyMs
        )
    }

    private fun loadMappedAsset(assetPath: String): MappedByteBuffer {
        context.assets.openFd(assetPath).use { afd ->
            FileInputStream(afd.fileDescriptor).use { inputStream ->
                val channel = inputStream.channel
                return channel.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength)
            }
        }
    }

    fun close() = synchronized(lock) {
        closeInternal()
    }

    private fun closeInternal() {
        try {
            interpreter?.close()
        } catch (e: Exception) {
            Log.w(TAG, "Error closing TFLite interpreter: ${e.message}")
        } finally {
            interpreter = null
            reusableInputBuffer = null
            reusableOutput = null
        }
    }
}
