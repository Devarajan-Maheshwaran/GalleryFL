package com.fgt.galleryfl.data.local

import android.content.ClipData
import android.content.Context
import android.content.Intent
import android.widget.Toast

/** Sharing is the only action that intentionally opens another app/chooser. */
object PhotoActions {
    fun share(context: Context, image: GalleryImage) {
        try {
            val intent = Intent(Intent.ACTION_SEND).apply {
                type = context.contentResolver.getType(image.uri) ?: "image/*"
                putExtra(Intent.EXTRA_STREAM, image.uri)
                clipData = ClipData.newUri(context.contentResolver, image.displayName, image.uri)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            context.startActivity(Intent.createChooser(intent, "Share photo"))
        } catch (e: Exception) {
            Toast.makeText(context, "Could not share this photo: ${e.localizedMessage}", Toast.LENGTH_LONG).show()
        }
    }
}
