package com.fgt.galleryfl.data.ml

import android.content.Context
import android.graphics.Bitmap
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel

data class ExtractedFeatures(
    val projection: FloatArray,
    val spatialMap: FloatArray
)

/** Runs the same frozen two-output TFLite backbone used by the server model contract. */
class FeatureExtractor(private val context: Context) {

    private var interpreter: Interpreter? = null

    private val imageSize = 224
    private val channels = 3
    private val bytesPerChannel = 4
    private val featureSize = 1024
    private val spatialSize = 7 * 7 * 1024

    private val inputBuffer = ByteBuffer.allocateDirect(
        imageSize * imageSize * channels * bytesPerChannel
    ).apply { order(ByteOrder.nativeOrder()) }
    private val outputBufferSpatial = ByteBuffer.allocateDirect(
        spatialSize * bytesPerChannel
    ).apply { order(ByteOrder.nativeOrder()) }
    private val outputBufferProjection = ByteBuffer.allocateDirect(
        featureSize * bytesPerChannel
    ).apply { order(ByteOrder.nativeOrder()) }

    private var projectionOutputIndex = -1
    private var spatialOutputIndex = -1

    init {
        // Interpreter calls arrive from indexing, viewing and sync workers.
        // A GPU delegate created on the UI thread cannot safely serve all of
        // those threads. Use a serialized CPU interpreter for this baseline.
        val options = Interpreter.Options().apply { setNumThreads(2) }

        val modelBuffer = loadModelFile("models/base_model.tflite")
        val loaded = Interpreter(modelBuffer, options)
        interpreter = loaded
        for (index in 0 until loaded.outputTensorCount) {
            val shape = loaded.getOutputTensor(index).shape()
            when {
                shape.contentEquals(intArrayOf(1, featureSize)) -> projectionOutputIndex = index
                shape.contentEquals(intArrayOf(1, 7, 7, featureSize)) -> spatialOutputIndex = index
            }
        }
        check(projectionOutputIndex >= 0) {
            "GalleryFL backbone does not expose a [1,1024] projection output"
        }
        android.util.Log.d(
            "FeatureExtractor",
            "Canonical model loaded: projection=$projectionOutputIndex spatial=$spatialOutputIndex"
        )
    }

    private fun loadModelFile(fileName: String): ByteBuffer {
        context.assets.openFd(fileName).use { descriptor ->
            FileInputStream(descriptor.fileDescriptor).use { stream ->
                return stream.channel.map(
                    FileChannel.MapMode.READ_ONLY, descriptor.startOffset, descriptor.declaredLength,
                )
            }
        }
    }

    @Synchronized
    fun extractFeatures(bitmap: Bitmap): ExtractedFeatures {
        checkNotNull(interpreter) { "Feature extractor is closed" }
        val resized = Bitmap.createScaledBitmap(bitmap, imageSize, imageSize, true)
        inputBuffer.rewind()
        val pixels = IntArray(imageSize * imageSize)
        resized.getPixels(pixels, 0, resized.width, 0, 0, resized.width, resized.height)
        for (pixel in pixels) {
            inputBuffer.putFloat(((pixel shr 16 and 0xFF) / 127.5f) - 1f)
            inputBuffer.putFloat(((pixel shr 8 and 0xFF) / 127.5f) - 1f)
            inputBuffer.putFloat(((pixel and 0xFF) / 127.5f) - 1f)
        }

        val outputs = mutableMapOf<Int, Any>()
        outputBufferProjection.rewind()
        outputs[projectionOutputIndex] = outputBufferProjection
        if (spatialOutputIndex >= 0) {
            outputBufferSpatial.rewind()
            outputs[spatialOutputIndex] = outputBufferSpatial
        }
        if (resized !== bitmap) resized.recycle()
        interpreter!!.runForMultipleInputsOutputs(arrayOf(inputBuffer), outputs)

        outputBufferProjection.rewind()
        val projection = FloatArray(featureSize)
        outputBufferProjection.asFloatBuffer().get(projection)
        val spatial = if (spatialOutputIndex >= 0) {
            outputBufferSpatial.rewind()
            FloatArray(spatialSize).also { outputBufferSpatial.asFloatBuffer().get(it) }
        } else {
            FloatArray(spatialSize)
        }
        return ExtractedFeatures(projection, spatial)
    }

    @Synchronized
    fun close() {
        interpreter?.close()
        interpreter = null
    }

    companion object {
        // Preserve the historical shipped head/client pairing; raw-image
        // training provenance is unavailable. DO NOT change this transform alone.
        // The graph also normalizes.
        // A raw-RGB profile needs fresh features and a matching retrained head.
        const val INPUT_PROFILE = "legacy_double_normalization_v1"
        const val BACKBONE_SHA256 = "24d30971cb279c7aeaf5700dafc8c3aa558a172a4fcd8436149f033a24687e50"
    }
}
