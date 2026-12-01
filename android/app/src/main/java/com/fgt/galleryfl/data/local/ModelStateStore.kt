package com.fgt.galleryfl.data.local

import android.content.Context
import android.util.AtomicFile
import com.fgt.galleryfl.data.ml.FeatureExtractor
import com.fgt.galleryfl.data.network.WeightSerializer
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder


data class ModelSnapshot(val weights: List<FloatArray>, val version: Int) {
    // Version numbers are coordinator-local: two servers can both be at v2.
    // Include tensor identity so switching servers cannot reuse stale photo tags.
    val identity: String = run {
        val digest = java.security.MessageDigest.getInstance("SHA-256")
        weights.forEach { layer ->
            val bytes = ByteBuffer.allocate(layer.size * 4).order(ByteOrder.LITTLE_ENDIAN)
            layer.forEach { bytes.putFloat(it) }
            digest.update(bytes.array())
        }
        "$version:" + digest.digest().joinToString("") { "%02x".format(it.toInt() and 0xff) }
    }
}

/** Weights, preprocessing profile and version are one recoverable atomic record. */
object ModelStateStore {
    private const val MAGIC = 0x46475432
    private fun file(context: Context) = AtomicFile(File(context.filesDir, "fgt_model_v2.bin"))

    @Synchronized
    fun save(context: Context, snapshot: ModelSnapshot) {
        require(snapshot.version > 0)
        val payload = WeightSerializer.serialize(snapshot.weights).toByteArray(Charsets.US_ASCII)
        val target = file(context)
        val stream = target.startWrite()
        try {
            val out = DataOutputStream(stream)
            out.writeInt(MAGIC)
            out.writeInt(snapshot.version)
            out.writeUTF(FeatureExtractor.INPUT_PROFILE)
            out.writeInt(payload.size)
            out.write(payload)
            out.flush()
            target.finishWrite(stream)
        } catch (e: Exception) {
            target.failWrite(stream)
            throw e
        }
    }

    @Synchronized
    fun load(context: Context): ModelSnapshot? {
        try {
            DataInputStream(file(context).openRead()).use { input ->
                require(input.readInt() == MAGIC)
                val version = input.readInt()
                require(version > 0 && input.readUTF() == FeatureExtractor.INPUT_PROFILE)
                val size = input.readInt()
                require(size in 1..(2 * WeightSerializer.RAW_BYTES))
                val bytes = ByteArray(size)
                input.readFully(bytes)
                require(input.read() == -1)
                return ModelSnapshot(WeightSerializer.deserialize(String(bytes, Charsets.US_ASCII)), version)
            }
        } catch (_: java.io.FileNotFoundException) {
            // One-time read of the old format. Never guess shapes or allocate
            // a size obtained from an unvalidated on-disk header.
            return loadLegacy(context)
        } catch (e: Exception) {
            android.util.Log.w("ModelStateStore", "Saved model is invalid; sync again", e)
            return null
        }
    }

    private fun loadLegacy(context: Context): ModelSnapshot? = try {
        val bytes = File(context.filesDir, "fgt_head.bin").readBytes()
        require(bytes.size == WeightSerializer.RAW_BYTES + 4)
        val input = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        require(input.int == 4)
        val weights = intArrayOf(1024 * 256, 256, 256 * 7, 7).map { size ->
            require(input.int == size)
            FloatArray(size) { input.float }.also { require(it.all { value -> value.isFinite() }) }
        }
        val version = context.getSharedPreferences("fgt_prefs", Context.MODE_PRIVATE).getInt("model_version", 0)
        require(version > 0)
        ModelSnapshot(weights, version).also { save(context, it) }
    } catch (_: Exception) {
        null
    }
}
