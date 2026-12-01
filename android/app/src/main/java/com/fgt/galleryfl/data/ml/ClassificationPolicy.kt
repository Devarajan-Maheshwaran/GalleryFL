package com.fgt.galleryfl.data.ml

/** One conservative decision rule for the viewer, indexer and pseudo-labels.
 * Confidence is a model score, not a measured probability of correctness.
 * A null result stays visible as Unclassified; it is never forced into a folder.
 */
object ClassificationPolicy {
    const val MIN_MARGIN = 0.10f

    fun select(
        probabilities: FloatArray,
        thresholds: FloatArray,
        minimumConfidence: Float = 0f,
    ): Int? {
        if (probabilities.size < 2 || probabilities.size != thresholds.size ||
            probabilities.any { !it.isFinite() || it !in 0f..1f } ||
            thresholds.any { !it.isFinite() } || !minimumConfidence.isFinite()) return null
        val top = probabilities.indices.maxByOrNull { probabilities[it] } ?: return null
        val runnerUp = probabilities.indices.filter { it != top }.maxOf { probabilities[it] }
        return top.takeIf {
            probabilities[top] >= maxOf(thresholds[top], minimumConfidence) &&
                probabilities[top] - runnerUp >= MIN_MARGIN
        }
    }
}
