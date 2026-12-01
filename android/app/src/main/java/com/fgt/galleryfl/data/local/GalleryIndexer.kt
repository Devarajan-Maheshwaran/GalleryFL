package com.fgt.galleryfl.data.local

import android.content.Context
import com.fgt.galleryfl.data.ml.ClassificationHead
import com.fgt.galleryfl.data.ml.ClassificationPolicy
import com.fgt.galleryfl.data.ml.FeatureExtractor
import com.fgt.galleryfl.data.ml.ThresholdResolver
import com.fgt.galleryfl.data.taxonomy.TaxonomyConfig
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext


data class IndexSummary(
    val total: Int = 0,
    val processed: Int = 0,
    val classified: Int = 0,
    val unclassified: Int = 0,
    val errors: Int = 0,
) {
    val pending: Int get() = (total - processed).coerceAtLeast(0)
    val description: String get() = "$processed/$total processed · $classified categorized · $unclassified unclassified · $errors failed"
}

data class GalleryIndexSnapshot(
    val albums: List<GalleryAlbum>,
    val unclassified: List<GalleryImage>,
    val failed: List<GalleryImage>,
    val pending: List<GalleryImage>,
    val summary: IndexSummary,
)

/** Indexing stays out of Compose. No raw image or feature leaves this class.
 * Batches are durable: interruption loses at most the last 19 processing results.
 * A later scan reuses only matching image/model/policy rows and retries errors.
 */
class GalleryIndexer(context: Context, private val extractor: FeatureExtractor) {
    private val appContext = context.applicationContext
    private val db = AppDatabase.getDatabase(appContext)
    private val repository = GalleryRepository(appContext)
    private val resolver = ThresholdResolver(LocalFeedbackStore(appContext))
    private val scanMutex = Mutex()

    private fun fingerprint(image: GalleryImage) = "${image.dateModified}:${image.displayName}"
    private fun key(modelIdentity: String, thresholds: FloatArray) =
        "${FeatureExtractor.INPUT_PROFILE}:$modelIdentity:${ClassificationPolicy.MIN_MARGIN}:${thresholds.joinToString(",")}"

    suspend fun scan(
        images: List<GalleryImage>, model: ModelSnapshot,
        onProgress: (IndexSummary) -> Unit = {},
    ): GalleryIndexSnapshot = scanMutex.withLock {
        withContext(Dispatchers.IO) {
            val thresholds = resolver.getThresholdsForAllClasses(TaxonomyConfig.NUM_CLASSES)
            val policyKey = key(model.identity, thresholds)
            val head = ClassificationHead(TaxonomyConfig.NUM_CLASSES).apply { setWeightsFlat(model.weights) }
            val saved = db.photoIndexDao().getAll().associateBy { it.imageUri }.toMutableMap()
            val feedback = db.feedbackDao().getAllFeedback().associateBy { it.imageId }
            val batch = mutableListOf<PhotoIndexEntity>()
            var classified = 0
            var uncertain = 0
            var errors = 0
            for ((position, image) in images.withIndex()) {
                currentCoroutineContext().ensureActive()
                val correction = feedback[image.id]
                val previous = saved[image.uri.toString()]
                val row = when {
                    correction != null -> null // The user's current decision always wins, including rejections.
                    previous != null && previous.fingerprint == fingerprint(image) && previous.policyKey == policyKey &&
                        previous.status != PhotoIndexEntity.ERROR -> previous
                    else -> {
                        val bitmap = repository.loadBitmap(image.uri)
                        try {
                            if (bitmap == null) error("decode_failed")
                            val probabilities = head.forward(extractor.extractFeatures(bitmap).projection)
                            val selected = ClassificationPolicy.select(probabilities, thresholds)
                            PhotoIndexEntity(
                                image.uri.toString(), fingerprint(image), policyKey,
                                if (selected == null) PhotoIndexEntity.UNCLASSIFIED else PhotoIndexEntity.CLASSIFIED,
                                selected, probabilities.maxOrNull() ?: 0f, System.currentTimeMillis(),
                            )
                        } catch (cancelled: CancellationException) {
                            throw cancelled
                        } catch (e: Exception) {
                            android.util.Log.w("GalleryIndexer", "Index failed for ${image.uri}: ${e.javaClass.simpleName}")
                            PhotoIndexEntity(image.uri.toString(), fingerprint(image), policyKey,
                                PhotoIndexEntity.ERROR, null, 0f, System.currentTimeMillis())
                        } finally {
                            bitmap?.recycle()
                        }
                    }
                }
                if (row != null) {
                    saved[row.imageUri] = row
                    if (row !== previous) batch.add(row)
                }
                when {
                    correction?.isConfirmed == true && correction.classIndex in 0 until TaxonomyConfig.NUM_CLASSES -> classified++
                    correction != null -> uncertain++
                    row?.status == PhotoIndexEntity.CLASSIFIED -> classified++
                    row?.status == PhotoIndexEntity.ERROR -> errors++
                    else -> uncertain++
                }
                if (batch.size >= 20) {
                    db.photoIndexDao().upsertAll(batch.toList())
                    batch.clear()
                }
                if (position % 10 == 0 || position == images.lastIndex) {
                    onProgress(IndexSummary(images.size, position + 1, classified, uncertain, errors))
                }
            }
            if (batch.isNotEmpty()) db.photoIndexDao().upsertAll(batch)
            snapshot(images, model.identity)
        }
    }

    /** Derive albums from the index plus authoritative feedback every time.
     * Old-model suggestions become pending, never silently presented as current.
     */
    suspend fun snapshot(images: List<GalleryImage>, modelIdentity: String): GalleryIndexSnapshot = withContext(Dispatchers.IO) {
        val thresholds = resolver.getThresholdsForAllClasses(TaxonomyConfig.NUM_CLASSES)
        val policyKey = key(modelIdentity, thresholds)
        val saved = db.photoIndexDao().getAll().associateBy { it.imageUri }
        val feedback = db.feedbackDao().getAllFeedback().associateBy { it.imageId }
        val matches = mutableMapOf<Int, MutableList<Pair<GalleryImage, Float>>>()
        val uncertain = mutableListOf<GalleryImage>()
        val failed = mutableListOf<GalleryImage>()
        val pending = mutableListOf<GalleryImage>()
        for (image in images) {
            val correction = feedback[image.id]
            val row = saved[image.uri.toString()]?.takeIf {
                it.fingerprint == fingerprint(image) && it.policyKey == policyKey
            }
            val classIndex = if (correction != null) {
                correction.classIndex.takeIf { correction.isConfirmed && it in 0 until TaxonomyConfig.NUM_CLASSES }
            } else row?.classIndex
            when {
                classIndex != null && classIndex in 0 until TaxonomyConfig.NUM_CLASSES ->
                    matches.getOrPut(classIndex) { mutableListOf() }.add(image to if (correction != null) 1f else row!!.confidence)
                correction != null || row?.status == PhotoIndexEntity.UNCLASSIFIED -> uncertain.add(image)
                row?.status == PhotoIndexEntity.ERROR -> failed.add(image)
                else -> pending.add(image)
            }
        }
        val albums = matches.toSortedMap().map { (classIndex, entries) ->
            val tag = TaxonomyConfig.modelTags[classIndex]
            GalleryAlbum("${tag.name}/${tag.name}", tag.name, entries.map { it.first },
                entries.map { it.second }.average().toFloat(), thresholds[classIndex], false)
        }
        GalleryIndexSnapshot(albums, uncertain, failed, pending,
            IndexSummary(images.size, images.size - pending.size, matches.values.sumOf { it.size }, uncertain.size, failed.size))
    }
}
