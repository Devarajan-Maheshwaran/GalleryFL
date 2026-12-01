package com.fgt.galleryfl.data.local

import android.content.Context
import android.net.Uri
import com.fgt.galleryfl.data.taxonomy.TaxonomyConfig
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject

/** Copy only user-confirmed categories, not a second inconsistent inference pass.
 * Originals are never modified. Android may redact location EXIF in streams.
 * Journal newly inserted targets before publication; Undo retains failures.
 */
class OrganizeExecutor(
    private val context: Context,
    private val albumCreator: AlbumCreator,
    private val db: AppDatabase,
) {
    suspend fun organize(albums: List<GalleryAlbum>): OrganizeOutcome = withContext(Dispatchers.IO) {
        val folders = mutableListOf<OpFolder>()
        val journal = mutableListOf<OpFolder>()
        var operationId = 0L
        val timestamp = System.currentTimeMillis()
        var failedCount = 0
        val feedback = db.feedbackDao().getAllFeedback().associateBy { it.imageId }
        for (group in albums) {
            val category = TaxonomyConfig.modelTags.indexOfFirst { it.name == group.tagName }
            // The measured legacy head is too weak for trusted file placement.
            // Virtual suggestions are reviewable, but only explicit confirmations
            // may create physical category copies.
            val originals = group.images.filter {
                !it.isOrganizedCopy && feedback[it.id]?.isConfirmed == true && feedback[it.id]?.classIndex == category
            }
            val pendingUris = mutableListOf<String>()
            val copied = albumCreator.createTagAlbum(group.tagName, originals.map { it.uri }) { target ->
                pendingUris.add(target.toString())
                val folder = OpFolder(group.tagName, "Pictures/FGT/${group.tagName}/", pendingUris.size, pendingUris.toList())
                val previous = journal.indexOfFirst { it.tag == group.tagName }
                if (previous < 0) journal.add(folder) else journal[previous] = folder
                operationId = db.operationLogDao().insertLog(OperationLogEntity(
                    id = operationId, operationType = "organize", timestamp = timestamp,
                    detailsJson = OpFolder.listToJson(journal),
                ))
            }
            failedCount += copied.failedUris.size
            if (copied.newUris.isNotEmpty()) {
                folders.add(OpFolder(group.tagName, copied.albumPath, copied.copiedCount, copied.newUris.map { it.toString() }))
            }
        }
        OrganizeOutcome(folders, folders.sumOf { it.copiedCount }, failedCount)
    }

    suspend fun undoLast(): Boolean = withContext(Dispatchers.IO) {
        val log = db.operationLogDao().getLatestLog() ?: return@withContext true
        val remaining = OpFolder.listFromJson(log.detailsJson).mapNotNull { folder ->
            val failed = folder.newUris.filter { value ->
                try {
                    val uri = Uri.parse(value)
                    val deleted = context.contentResolver.delete(uri, null, null)
                    if (deleted > 0) false else context.contentResolver.query(
                        uri, arrayOf(android.provider.MediaStore.Images.Media._ID), null, null, null,
                    )?.use { it.moveToFirst() } ?: true // Unknown is not confirmed deletion.
                } catch (_: Exception) { true }
            }
            if (failed.isEmpty()) null else folder.copy(copiedCount = failed.size, newUris = failed)
        }
        if (remaining.isEmpty()) db.operationLogDao().deleteLog(log.id)
        else db.operationLogDao().insertLog(log.copy(detailsJson = OpFolder.listToJson(remaining)))
        remaining.isEmpty()
    }
}

data class OpFolder(val tag: String, val folderPath: String, val copiedCount: Int, val newUris: List<String>) {
    companion object {
        fun listToJson(folders: List<OpFolder>): String = JSONArray().apply {
            folders.forEach { f -> put(JSONObject().apply {
                put("tag", f.tag); put("folderPath", f.folderPath); put("copiedCount", f.copiedCount)
                put("newUris", JSONArray(f.newUris))
            }) }
        }.toString()

        fun listFromJson(json: String): List<OpFolder> {
            val array = JSONArray(json)
            return (0 until array.length()).map { index ->
                val row = array.getJSONObject(index)
                val uris = row.getJSONArray("newUris")
                OpFolder(row.getString("tag"), row.getString("folderPath"), row.getInt("copiedCount"),
                    (0 until uris.length()).map { uris.getString(it) })
            }
        }
    }
}

data class OrganizeOutcome(val folders: List<OpFolder>, val totalCopied: Int, val failedCount: Int = 0)
