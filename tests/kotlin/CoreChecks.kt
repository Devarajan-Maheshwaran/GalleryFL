import com.fgt.galleryfl.data.ml.ClassificationHead
import com.fgt.galleryfl.data.ml.ClassificationPolicy
import com.fgt.galleryfl.data.ml.DPNoiseInjector
import com.fgt.galleryfl.data.ml.LocalTrainer
import com.fgt.galleryfl.data.network.WeightSerializer
import com.fgt.galleryfl.data.taxonomy.TaxonomyConfig
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs

/** JVM execution of production math/codec, NOT an Android UI/device test. */
fun main(args: Array<String>) {
    val weights = WeightSerializer.deserialize(File(args[0]).readText())
    val encoded = WeightSerializer.serialize(weights)
    check(WeightSerializer.deserialize(encoded).zip(weights).all { (a, b) -> a.contentEquals(b) })
    fun rejectMalformed(value: String) {
        check(runCatching { WeightSerializer.deserialize(value) }.isFailure)
    }
    rejectMalformed("not!base64")
    rejectMalformed(encoded.dropLast(4))
    val compressed = java.util.Base64.getDecoder().decode(encoded)
    rejectMalformed(java.util.Base64.getEncoder().encodeToString(compressed + byteArrayOf(1)))
    check(runCatching { WeightSerializer.serialize(weights.dropLast(1)) }.isFailure)
    val nonfinite = weights.map { it.copyOf() }.also { it[3][0] = Float.NaN }
    check(runCatching { WeightSerializer.serialize(nonfinite) }.isFailure)
    val input = ByteBuffer.wrap(File(args[1]).readBytes()).order(ByteOrder.LITTLE_ENDIAN)
    val count = input.int
    val features = mutableListOf<FloatArray>()
    val labels = mutableListOf<Int>()
    repeat(count) {
        labels.add(input.int)
        features.add(FloatArray(1024) { input.float })
    }
    val head = ClassificationHead().apply { setWeightsFlat(weights) }
    val probabilities = features.map { head.forward(it) }
    val thresholds = TaxonomyConfig.modelTags.map { it.defaultThreshold }.toFloatArray()
    val decisions = probabilities.map { ClassificationPolicy.select(it, thresholds) }
    check(ClassificationPolicy.select(floatArrayOf(.55f,.45f), floatArrayOf(.8f,.8f)) == null)
    check(ClassificationPolicy.select(floatArrayOf(.2f,.8f), floatArrayOf(.8f,1.01f)) == null)
    check(ClassificationPolicy.select(floatArrayOf(.9f,.1f), floatArrayOf(.8f,.8f)) == 0)
    check(ClassificationPolicy.select(floatArrayOf(Float.NaN,.1f), floatArrayOf(.8f,.8f)) == null)
    val trainRows = features.indices.filter { labels[it] >= 0 }
    val targets = trainRows.map { i -> FloatArray(7).apply { this[labels[i]] = 1f } }
    val result = LocalTrainer(ClassificationHead()).train(
        featuresList = trainRows.map { features[it] }, targetsList = targets,
        globalWeights = weights, epochs = 2, dpEpsilon = 0f,
    )
    check(result.updatedWeights[0].contentEquals(weights[0]) && result.updatedWeights[1].contentEquals(weights[1]))
    check(result.updatedWeights.all { layer -> layer.all { it.isFinite() } })
    check(result.numSamples == trainRows.size && result.localLoss.isFinite() && result.localAccuracy in 0f..1f)
    check(result.updatedWeights[3].indices.any { result.updatedWeights[3][it] != weights[3][it] })
    File(args[3]).writeText(WeightSerializer.serialize(result.updatedWeights))
    val sigma = DPNoiseInjector(3f, 1e-5f, 1f, 100, steps = 3).sigma
    check(sigma.isFinite() && sigma > 0f)
    val noisyA = DPNoiseInjector(3f, 1e-5f, 1f, 100).addNoise(listOf(floatArrayOf(0f)))[0][0]
    val noisyB = DPNoiseInjector(3f, 1e-5f, 1f, 100).addNoise(listOf(floatArrayOf(0f)))[0][0]
    check(noisyA != noisyB) // SecureRandom, never a deployment seed.
    val json = """{
      "labels": [${TaxonomyConfig.modelTags.joinToString(",") { "\"${it.id}\"" }}],
      "predictions": [${probabilities.joinToString(",") { "[" + it.joinToString(",") + "]" }}],
      "selected_classes": [${decisions.joinToString(",") { it?.toString() ?: "null" }}],
      "trained_examples": ${trainRows.size},
      "frozen_layers_unchanged": true,
      "sigma_epsilon3_delta1e5_clip1_n100_steps3": $sigma,
      "secure_random_releases_differ": true,
      "codec_round_trip": true,
      "codec_rejects_malformed_payloads": true,
      "policy_boundary_checks": true
    }"""
    File(args[2]).writeText(json)
}
