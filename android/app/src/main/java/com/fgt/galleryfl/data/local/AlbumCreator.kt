package com.fgt.galleryfl.data.local

import android.content.ContentValues
import android.content.Context
import android.net.Uri
import android.provider.MediaStore
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext

class AlbumCreator(private val context: Context) {
    /** Journal an inserted target BEFORE copying/publishing, so interruption or
     * a later source failure does not lose Undo for already created targets.
     * MediaStore insert + Room journal are still not one atomic transaction.
     */
    suspend fun createTagAlbum(
        tagName: String,
        imageUris: List<Uri>,
        onCreated: suspend (Uri) -> Unit = {},
    ): AlbumResult = withContext(Dispatchers.IO) {
        require(tagName.matches(Regex("[A-Za-z][A-Za-z ]*"))) { "Invalid category folder" }
        val path = "Pictures/FGT/$tagName/"
        val created = mutableListOf<Uri>()
        val failed = mutableListOf<Uri>()
        val resolver = context.contentResolver
        for (source in imageUris) {
            currentCoroutineContext().ensureActive()
            var target: Uri? = null
            var journaled = false
            try {
                val original = getFileName(source) ?: "photo.jpg"
                val name = "FGT_${source.lastPathSegment}_$original"
                val exists = resolver.query(
                    MediaStore.Images.Media.EXTERNAL_CONTENT_URI, arrayOf(MediaStore.Images.Media._ID),
                    "${MediaStore.Images.Media.RELATIVE_PATH} = ? AND ${MediaStore.Images.Media.DISPLAY_NAME} = ?",
                    arrayOf(path, name), null,
                )?.use { it.moveToFirst() } ?: error("Could not check for existing copies")
                if (exists) continue
                val values = ContentValues().apply {
                    put(MediaStore.Images.Media.DISPLAY_NAME, name)
                    put(MediaStore.Images.Media.MIME_TYPE, resolver.getType(source) ?: "image/jpeg")
                    put(MediaStore.Images.Media.RELATIVE_PATH, path)
                    put(MediaStore.Images.Media.IS_PENDING, 1)
                }
                val inserted = checkNotNull(resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values))
                target = inserted
                withContext(NonCancellable) { onCreated(inserted) }
                journaled = true
                currentCoroutineContext().ensureActive()
                checkNotNull(resolver.openInputStream(source)).use { input ->
                    checkNotNull(resolver.openOutputStream(inserted)).use { output -> input.copyTo(output) }
                }
                currentCoroutineContext().ensureActive()
                check(resolver.update(inserted, ContentValues().apply {
                    put(MediaStore.Images.Media.IS_PENDING, 0)
                }, null, null) > 0) { "Copy could not be published" }
                created.add(inserted)
            } catch (cancelled: CancellationException) {
                target?.let { runCatching { resolver.delete(it, null, null) } }
                throw cancelled
            } catch (error: Exception) {
                target?.let { runCatching { resolver.delete(it, null, null) } }
                // Do not start any more copies if their recovery log is broken.
                if (target != null && !journaled) throw error
                failed.add(source)
            }
        }
        AlbumResult(path, created.size, failed, created)
    }

    private fun getFileName(uri: Uri): String? = context.contentResolver.query(
        uri, arrayOf(MediaStore.MediaColumns.DISPLAY_NAME), null, null, null,
    )?.use { if (it.moveToFirst()) it.getString(0) else null }
}

data class AlbumResult(val albumPath: String, val copiedCount: Int, val failedUris: List<Uri>, val newUris: List<Uri>)
