package com.fgt.galleryfl.data.network

import android.content.Context
import android.os.Build
import com.fgt.galleryfl.data.local.AppDatabase
import com.fgt.galleryfl.data.local.GalleryRepository
import com.fgt.galleryfl.data.local.LocalFeedbackStore
import com.fgt.galleryfl.data.local.MediaStateStore
import com.fgt.galleryfl.data.local.ModelSnapshot
import com.fgt.galleryfl.data.local.ModelStateStore
import com.fgt.galleryfl.data.ml.ClassificationHead
import com.fgt.galleryfl.data.ml.FeatureExtractor
import com.fgt.galleryfl.data.ml.LocalTrainer
import com.fgt.galleryfl.data.ml.PseudoLabelGenerator
import com.fgt.galleryfl.data.ml.ThresholdResolver
import com.fgt.galleryfl.data.taxonomy.TaxonomyConfig
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import okhttp3.OkHttpClient
import kotlin.random.Random


data class SyncConnection(val clientId: String, val model: ModelSnapshot)
data class SyncRoundResult(val message: String, val model: ModelSnapshot)

/** All model downloads and local rounds share one mutex. Screens never hold
 * training tensors/bitmaps or implement networking and pseudo-label selection.
 * This is an in-process service, not a persistent background scheduler.
 */
class GallerySyncEngine(context: Context, private val http: OkHttpClient, private val extractor: FeatureExtractor) {
    private val appContext = context.applicationContext
    private val mutex = Mutex()
    private var lastCompletedRequest: String? = null

    suspend fun connect(url: String, token: String, clientId: String): SyncConnection = mutex.withLock {
        withContext(Dispatchers.IO) {
            val api = RetrofitClient.getApiService(url, http)
            val registration = api.register(token, RegisterRequest(Build.MODEL, "User-${clientId.take(4)}", clientId))
            val model = download(api)
            appContext.getSharedPreferences("fgt_prefs", Context.MODE_PRIVATE).edit()
                .putString("last_server_url", url).putString("last_access_token", token)
                .putString("last_registered_client_id", registration.client_id).apply()
            // No automatic tag-usage uploads. Images/features stay local;
            // counts and metrics in a training submission are not DP-protected.
            SyncConnection(registration.client_id, model)
        }
    }

    suspend fun pull(url: String): ModelSnapshot = mutex.withLock {
        withContext(Dispatchers.IO) { download(RetrofitClient.getApiService(url, http)) }
    }

    private suspend fun download(api: FGTApiService): ModelSnapshot {
        // A full checkpoint avoids applying a delta to a different persisted
        // base after process death. The existing delta endpoint stays supported.
        val response = api.getCurrentModel(0)
        check(response.isSuccessful) { "Model download failed (${response.code()})" }
        val backbone = response.headers()["X-Model-Backbone-SHA256"] ?: FeatureExtractor.BACKBONE_SHA256
        require(backbone == FeatureExtractor.BACKBONE_SHA256) { "Server head belongs to a different backbone" }
        val profile = response.headers()["X-Model-Input-Profile"] ?: FeatureExtractor.INPUT_PROFILE
        require(profile == FeatureExtractor.INPUT_PROFILE) { "Model preprocessing mismatch; install a matching app/head pair" }
        val version = response.headers()["X-Model-Version"]?.toIntOrNull() ?: error("Missing model version")
        val weights = WeightSerializer.deserialize(response.body()?.string() ?: error("Empty model response"))
        return ModelSnapshot(weights, version).also { ModelStateStore.save(appContext, it) }
    }

    suspend fun trainRound(url: String, token: String, clientId: String, round: Int, config: FLRoundConfig): SyncRoundResult = mutex.withLock {
        withContext(Dispatchers.IO) {
            val api = RetrofitClient.getApiService(url, http)
            val model = download(api)
            val requestKey = "$url:$clientId:${config.sessionId}:$round:${model.version}"
            if (requestKey == lastCompletedRequest) return@withContext SyncRoundResult("Round $round already handled", model)
            if (config.modelVersion != null && config.modelVersion != model.version) {
                return@withContext SyncRoundResult("Ignored an expired round request", model)
            }
            val repository = GalleryRepository(appContext)
            val feedback = AppDatabase.getDatabase(appContext).feedbackDao().getAllFeedback().associateBy { it.imageId }
            val excluded = (MediaStateStore.getTrashed(appContext) + MediaStateStore.getArchived(appContext)).toSet()
            val all = repository.fetchRecentImages().filter { !it.isOrganizedCopy && it.uri.toString() !in excluded }
            val rng = Random(round) // Coverage rotation only; not a DP randomness source.
            val corrected = all.filter { feedback[it.id]?.isConfirmed == true }.shuffled(rng).take(MAX_LOCAL_IMAGES)
            val correctedIds = corrected.map { it.id }.toSet()
            val remaining = all.filter { it.id !in correctedIds && feedback[it.id] == null }.shuffled(rng)
            val candidates = corrected + remaining.take(MAX_LOCAL_IMAGES - corrected.size)
            val head = ClassificationHead(TaxonomyConfig.NUM_CLASSES).apply { setWeightsFlat(model.weights) }
            val pseudo = PseudoLabelGenerator(ThresholdResolver(LocalFeedbackStore(appContext)), head, config.pseudoLabelThreshold)
            val features = mutableListOf<FloatArray>()
            val targets = mutableListOf<FloatArray>()
            val sampleWeights = mutableListOf<Float>()
            var humanCount = 0
            var pseudoCount = 0
            for (image in candidates) {
                currentCoroutineContext().ensureActive()
                val bitmap = repository.loadBitmap(image.uri) ?: continue
                try {
                    val feature = extractor.extractFeatures(bitmap).projection
                    val correction = feedback[image.id]
                    if (correction?.isConfirmed == true && correction.classIndex in 0 until TaxonomyConfig.NUM_CLASSES) {
                        features.add(feature)
                        targets.add(FloatArray(TaxonomyConfig.NUM_CLASSES).also { it[correction.classIndex] = 1f })
                        sampleWeights.add(1f)
                        humanCount++
                    } else if (correction == null && config.pseudoLabelWeight > 0f) {
                        val prediction = pseudo.generatePseudoLabel(feature) ?: continue
                        features.add(feature)
                        targets.add(prediction.targets)
                        sampleWeights.add(config.pseudoLabelWeight)
                        pseudoCount++
                    }
                } catch (cancelled: CancellationException) {
                    throw cancelled
                } catch (error: Exception) {
                    android.util.Log.w("GallerySyncEngine", "Skipped unreadable training photo ${image.id}", error)
                } finally {
                    bitmap.recycle()
                }
            }
            if (features.size < config.minLocalSamples) {
                api.skipUpdate(token, SkipUpdateRequest(clientId, round, model.version, "only_${features.size}_usable_examples",
                    config.sessionId.takeUnless { it == "legacy" }))
                lastCompletedRequest = requestKey
                return@withContext SyncRoundResult("Round $round skipped: ${features.size} usable photos; add category corrections", model)
            }
            val result = LocalTrainer(ClassificationHead(TaxonomyConfig.NUM_CLASSES), config.mu).train(
                features, targets, sampleWeights, model.weights, config.localEpochs, config.learningRate,
                config.dpEpsilon, config.dpDelta, config.maxGradNorm,
            )
            currentCoroutineContext().ensureActive()
            api.submitUpdate(token, ClientUpdateRequest(
                clientId, WeightSerializer.serialize(result.updatedWeights), result.numSamples,
                humanCount, pseudoCount, result.localLoss, result.localAccuracy, round, model.version,
                config.sessionId.takeUnless { it == "legacy" },
            ))
            lastCompletedRequest = requestKey
            SyncRoundResult("Round $round update sent ($humanCount corrected, $pseudoCount suggested)", model)
        }
    }

    companion object {
        // A training/memory budget, NOT a browsing or scan limit.
        const val MAX_LOCAL_IMAGES = 100
    }
}
