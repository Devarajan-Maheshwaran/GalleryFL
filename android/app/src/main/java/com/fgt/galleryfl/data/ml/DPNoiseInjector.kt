package com.fgt.galleryfl.data.ml

import java.security.SecureRandom
import kotlin.math.ln
import kotlin.math.sqrt

/** Gaussian mechanism for fixed-size, replace-one example adjacency.
 * Only protects the parameter vector, conditional on selection/count being public.
 * Counts, participation, metrics and pseudo-label selection are not protected.
 */
class DPNoiseInjector(
    epsilon: Float,
    delta: Float,
    sensitivity: Float,
    numSamples: Int,
    steps: Int = 1,
    private val random: SecureRandom = SecureRandom()
) {
    init {
        require(epsilon.isFinite() && epsilon > 0f) { "epsilon must be positive when DP is enabled" }
        require(delta > 0f && delta < 1f) { "delta must be in (0, 1)" }
        require(sensitivity.isFinite() && sensitivity > 0f) { "sensitivity must be positive" }
        require(numSamples > 0 && steps > 0) { "numSamples and steps must be positive" }
    }

    /** k Gaussian steps compose to rho-zCDP; epsilon = rho + 2 sqrt(rho log(1/delta)).
     * Replacing one clipped example changes the average by at most 2C/n.
     * This avoids the old C/n sensitivity and the small-epsilon-only approximation.
     */
    val sigma: Float = run {
        val logDelta = ln(1.0 / delta.toDouble())
        val rootRho = epsilon / (sqrt(logDelta + epsilon) + sqrt(logDelta))
        val rho = rootRho * rootRho
        ((2.0 * sensitivity / numSamples) * sqrt(steps / (2.0 * rho))).toFloat()
    }

    fun addNoise(gradients: List<FloatArray>): List<FloatArray> {
        return gradients.map { layer ->
            FloatArray(layer.size) { index ->
                layer[index] + random.nextGaussian().toFloat() * sigma
            }
        }
    }
}
