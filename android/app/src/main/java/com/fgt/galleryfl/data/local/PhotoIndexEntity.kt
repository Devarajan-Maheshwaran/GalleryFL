package com.fgt.galleryfl.data.local

import androidx.room.Entity
import androidx.room.PrimaryKey

/** Per-photo processing state, including abstentions and failures, not only album membership. */
@Entity(tableName = "photo_index")
data class PhotoIndexEntity(
    @PrimaryKey val imageUri: String,
    val fingerprint: String,
    val policyKey: String,
    val status: String,
    val classIndex: Int?,
    val confidence: Float,
    val updatedAt: Long,
) {
    companion object {
        const val CLASSIFIED = "classified"
        const val UNCLASSIFIED = "unclassified"
        const val ERROR = "error"
    }
}
