package com.fgt.galleryfl.data.local

import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import android.provider.MediaStore
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlin.math.roundToInt


data class GalleryImage(
    val id: Long,
    val uri: Uri,
    val displayName: String,
    val dateAdded: Long,
    val dateModified: Long = 0,
    val relativePath: String = "",
) {
    val isOrganizedCopy: Boolean get() = relativePath.startsWith("Pictures/FGT/", ignoreCase = true)
}

data class GalleryAlbum(
    val folderPath: String,
    val tagName: String,
    val images: List<GalleryImage>,
    val averageConfidence: Float,
    val thresholdUsed: Float,
    val localPersonalizationAffected: Boolean,
)

class GalleryRepository(private val context: Context) {
    /** Bound decoded memory, not library coverage. Callers own and recycle this bitmap. */
    suspend fun loadBitmap(uri: Uri, maxDimension: Int = 2048): Bitmap? = withContext(Dispatchers.IO) {
        require(maxDimension > 0)
        try {
            val source = ImageDecoder.createSource(context.contentResolver, uri)
            ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
                decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                val scale = minOf(1.0, maxDimension.toDouble() / maxOf(info.size.width, info.size.height))
                decoder.setTargetSize(
                    (info.size.width * scale).roundToInt().coerceAtLeast(1),
                    (info.size.height * scale).roundToInt().coerceAtLeast(1),
                )
            }
        } catch (e: Exception) {
            android.util.Log.w("GalleryRepository", "Cannot decode $uri: ${e.javaClass.simpleName}")
            null
        }
    }

    /** No default photo cap. A bound is only for explicitly bounded local learning. */
    suspend fun fetchRecentImages(limit: Int? = null): List<GalleryImage> = withContext(Dispatchers.IO) {
        require(limit == null || limit > 0)
        val images = mutableListOf<GalleryImage>()
        val projection = arrayOf(
            MediaStore.Images.Media._ID, MediaStore.Images.Media.DISPLAY_NAME,
            MediaStore.Images.Media.DATE_TAKEN, MediaStore.Images.Media.DATE_ADDED,
            MediaStore.Images.Media.DATE_MODIFIED, MediaStore.Images.Media.RELATIVE_PATH,
        )
        val sortOrder = "${MediaStore.Images.Media.DATE_TAKEN} DESC, ${MediaStore.Images.Media.DATE_ADDED} DESC"
        context.contentResolver.query(
            MediaStore.Images.Media.EXTERNAL_CONTENT_URI, projection, null, null, sortOrder,
        )?.use { cursor ->
            val idColumn = cursor.getColumnIndexOrThrow(MediaStore.Images.Media._ID)
            val nameColumn = cursor.getColumnIndexOrThrow(MediaStore.Images.Media.DISPLAY_NAME)
            val takenColumn = cursor.getColumnIndexOrThrow(MediaStore.Images.Media.DATE_TAKEN)
            val addedColumn = cursor.getColumnIndexOrThrow(MediaStore.Images.Media.DATE_ADDED)
            val modifiedColumn = cursor.getColumnIndexOrThrow(MediaStore.Images.Media.DATE_MODIFIED)
            val pathColumn = cursor.getColumnIndexOrThrow(MediaStore.Images.Media.RELATIVE_PATH)
            while ((limit == null || images.size < limit) && cursor.moveToNext()) {
                val id = cursor.getLong(idColumn)
                val taken = cursor.getLong(takenColumn)
                images.add(GalleryImage(
                    id = id,
                    uri = Uri.withAppendedPath(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, id.toString()),
                    displayName = cursor.getString(nameColumn) ?: "Photo $id",
                    dateAdded = if (taken > 0) taken / 1000 else cursor.getLong(addedColumn),
                    dateModified = cursor.getLong(modifiedColumn),
                    relativePath = cursor.getString(pathColumn) ?: "",
                ))
            }
        }
        images.sortedByDescending { it.dateAdded }
    }
}
