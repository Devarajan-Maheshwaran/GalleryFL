package com.fgt.galleryfl.data.network

import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Base64
import java.util.zip.Deflater
import java.util.zip.Inflater

/** The wire contract is unchanged: base64(zlib(concat(uint32 length, float32 tensor))). */
object WeightSerializer {
    private val sizes = intArrayOf(1024 * 256, 256, 256 * 7, 7)
    const val RAW_BYTES = 1056812

    fun serialize(weights: List<FloatArray>): String {
        require(weights.size == sizes.size)
        val raw = ByteBuffer.allocate(RAW_BYTES).order(ByteOrder.LITTLE_ENDIAN)
        weights.forEachIndexed { index, layer ->
            require(layer.size == sizes[index] && layer.all { it.isFinite() }) { "Invalid tensor $index" }
            raw.putInt(layer.size * 4)
            layer.forEach { raw.putFloat(it) }
        }
        val deflater = Deflater()
        try {
            deflater.setInput(raw.array())
            deflater.finish()
            val compressed = ByteArrayOutputStream()
            val buffer = ByteArray(8192)
            while (!deflater.finished()) compressed.write(buffer, 0, deflater.deflate(buffer))
            return Base64.getEncoder().encodeToString(compressed.toByteArray())
        } finally {
            deflater.end()
        }
    }

    fun deserialize(encoded: String): List<FloatArray> {
        require(encoded.length <= 2 * RAW_BYTES) { "Weight payload is too large" }
        val compressed = Base64.getDecoder().decode(encoded)
        val inflater = Inflater()
        val raw = ByteArray(RAW_BYTES + 1)
        var count = 0
        try {
            inflater.setInput(compressed)
            while (!inflater.finished() && count < raw.size) {
                val n = inflater.inflate(raw, count, raw.size - count)
                require(n > 0 || inflater.finished()) { "Truncated or unsupported compressed stream" }
                count += n
            }
            require(count == RAW_BYTES && inflater.finished() && inflater.remaining == 0) {
                "Invalid head size or trailing compressed data"
            }
        } finally {
            inflater.end()
        }
        val input = ByteBuffer.wrap(raw, 0, count).order(ByteOrder.LITTLE_ENDIAN)
        return sizes.mapIndexed { index, size ->
            require(input.int == size * 4) { "Tensor $index shape differs from the seven-parent contract" }
            FloatArray(size) { input.float }.also { layer ->
                require(layer.all { it.isFinite() }) { "Non-finite tensor $index" }
            }
        }
    }
}
