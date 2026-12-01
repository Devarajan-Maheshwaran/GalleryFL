package com.fgt.galleryfl.ui.screens

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.Archive
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Favorite
import androidx.compose.material.icons.outlined.AutoAwesome
import androidx.compose.material.icons.outlined.Undo
import androidx.compose.material3.*
import androidx.compose.animation.core.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import coil3.compose.AsyncImage
import com.fgt.galleryfl.data.local.GalleryAlbum
import com.fgt.galleryfl.data.local.GalleryImage
import com.fgt.galleryfl.data.local.GalleryIndexSnapshot
import com.fgt.galleryfl.data.local.IndexSummary
import com.fgt.galleryfl.data.local.MediaStateStore
import com.fgt.galleryfl.ui.components.*
import com.fgt.galleryfl.ui.theme.FGTColors
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

@Composable
fun ExploreScreen(
    photos: List<GalleryImage>,
    smartAlbums: List<GalleryAlbum>,
    isScanning: Boolean,
    onScanClick: () -> Unit,
    onCancelScan: () -> Unit = {},
    onAlbumClick: (GalleryAlbum) -> Unit,
    onOrganizeClick: () -> Unit = {},
    onUndoClick: () -> Unit = {},
    canUndo: Boolean = false,
    modelReady: Boolean = true,
    onImageClick: (GalleryImage) -> Unit = {},
    scanSummary: IndexSummary = IndexSummary(),
    indexSnapshot: GalleryIndexSnapshot? = null,
    refreshKey: Int = 0,
    isOrganizing: Boolean = false,
    statusText: String = "",
) {
    val context = androidx.compose.ui.platform.LocalContext.current

    // For You utilities: Favorites / Archive / Trash. Selecting one shows that
    // collection; null shows the AI-generated albums.
    var mediaView by remember { mutableStateOf<String?>(null) }
    var mediaImages by remember { mutableStateOf<List<GalleryImage>>(emptyList()) }
    var selectedCategory by remember { mutableStateOf<String?>(null) }
    BackHandler(enabled = mediaView != null) { mediaView = null }

    LaunchedEffect(mediaView, photos, refreshKey, indexSnapshot) {
        if (mediaView == null) {
            mediaImages = emptyList()
            return@LaunchedEffect
        }
        val trash = MediaStateStore.getTrashed(context).toSet()
        val uris = when (mediaView) {
            "favorites" -> MediaStateStore.getFavorites(context).filter { it !in trash }
            "archive" -> MediaStateStore.getArchived(context).filter { it !in trash }
            "trash" -> trash.toList()
            "unclassified" -> indexSnapshot?.unclassified?.map { it.uri.toString() } ?: emptyList()
            "failed" -> indexSnapshot?.failed?.map { it.uri.toString() } ?: emptyList()
            "pending" -> indexSnapshot?.pending?.map { it.uri.toString() } ?: emptyList()
            else -> emptyList()
        }
        val byUri = photos.associateBy { it.uri.toString() }
        mediaImages = withContext(Dispatchers.IO) { uris.mapNotNull { byUri[it] } }
    }

    Column(modifier = Modifier.fillMaxSize()) {
        Text(
            "For You",
            style = MaterialTheme.typography.headlineLarge,
            fontWeight = FontWeight.Bold,
            color = FGTColors.TextPrimary,
            modifier = Modifier.padding(start = 16.dp, top = 24.dp, bottom = 8.dp)
        )

        FederatedIntelligenceIndicator(isActive = isScanning)
        Text(
            scanSummary.description + " · ${scanSummary.pending} pending",
            style = MaterialTheme.typography.labelSmall, color = FGTColors.TextSecondary,
            modifier = Modifier.padding(horizontal = 16.dp, vertical = 4.dp),
        )
        if (statusText.isNotBlank()) Text(
            statusText, style = MaterialTheme.typography.bodySmall, color = FGTColors.TextSecondary,
            modifier = Modifier.padding(horizontal = 16.dp, vertical = 4.dp), maxLines = 3,
        )
        LazyRow(contentPadding = PaddingValues(horizontal = 16.dp), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            items(listOf("unclassified" to "Unclassified", "pending" to "Not scanned", "failed" to "Failed")) { (id, name) ->
                FilterChip(selected = mediaView == id, onClick = { mediaView = if (mediaView == id) null else id }, label = { Text(name) })
            }
        }

        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(start = 16.dp, end = 16.dp, bottom = 8.dp),
            horizontalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Button(onClick = onScanClick, enabled = !isScanning && !isOrganizing) { Text("Scan") }
            Button(onClick = onOrganizeClick, enabled = smartAlbums.isNotEmpty() && !isScanning && !isOrganizing) {
                Icon(Icons.Outlined.AutoAwesome, contentDescription = null, modifier = Modifier.size(18.dp))
                Spacer(Modifier.width(6.dp))
                Text("Organize")
            }
            if (canUndo) {
                OutlinedButton(onClick = onUndoClick, enabled = !isScanning && !isOrganizing) {
                    Icon(Icons.Outlined.Undo, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(6.dp))
                    Text("Undo")
                }
            }
        }

        // Favorites / Archive / Trash utilities (formerly the separate Albums tab).
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(start = 16.dp, end = 16.dp, bottom = 4.dp),
            horizontalArrangement = Arrangement.SpaceEvenly
        ) {
            ForYouUtilityItem("Favorites", Icons.Default.Favorite, mediaView == "favorites") { mediaView = "favorites" }
            ForYouUtilityItem("Archive", Icons.Default.Archive, mediaView == "archive") { mediaView = "archive" }
            ForYouUtilityItem("Trash", Icons.Default.Delete, mediaView == "trash") { mediaView = "trash" }
        }

        if (mediaView != null) {
            // Dedicated collection view for the chosen utility.
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp, vertical = 4.dp)
            ) {
                IconButton(onClick = { mediaView = null }) {
                    Icon(Icons.AutoMirrored.Filled.ArrowBack, contentDescription = "Back", tint = FGTColors.TextPrimary)
                }
                Spacer(Modifier.width(8.dp))
                Text(
                    mediaView!!.replaceFirstChar { it.uppercase() },
                    style = MaterialTheme.typography.titleLarge,
                    fontWeight = FontWeight.Bold,
                    color = FGTColors.TextPrimary
                )
                Spacer(Modifier.width(8.dp))
                Text("${mediaImages.size}", style = MaterialTheme.typography.bodyMedium, color = FGTColors.TextSecondary)
            }
            if (mediaImages.isEmpty()) {
                Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                    Text("Nothing here yet", color = FGTColors.TextSecondary, textAlign = TextAlign.Center)
                }
            } else {
                LazyVerticalGrid(
                    columns = GridCells.Fixed(3),
                    modifier = Modifier.fillMaxSize().padding(horizontal = 16.dp),
                    contentPadding = PaddingValues(vertical = 8.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    items(mediaImages) { img ->
                        AsyncImage(
                            model = img.uri,
                            contentDescription = null,
                            modifier = Modifier
                                .aspectRatio(1f)
                                .clip(RoundedCornerShape(14.dp))
                                .clickable { onImageClick(img) },
                            contentScale = ContentScale.Crop
                        )
                    }
                }
            }
        } else if (smartAlbums.isEmpty() && !isScanning) {
            Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                GlassContainer(
                    modifier = Modifier.widthIn(max = 320.dp).padding(24.dp),
                    cornerRadius = 28.dp
                ) {
                    Column(
                        Modifier.padding(28.dp),
                        horizontalAlignment = Alignment.CenterHorizontally
                    ) {
                        Icon(Icons.Outlined.AutoAwesome, null, Modifier.size(64.dp), tint = FGTColors.AccentPrimary)
                        Spacer(Modifier.height(16.dp))
                        Text("Review category suggestions here. Uncertain photos stay in Unclassified.", color = FGTColors.TextSecondary, textAlign = TextAlign.Center)
                        Spacer(Modifier.height(24.dp))
                        Button(onClick = onScanClick) { Text("Scan & Group") }
                    }
                }
            }
        } else if (isScanning) {
            Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                Column(horizontalAlignment = Alignment.CenterHorizontally) {
                    CircularProgressIndicator(color = FGTColors.AccentPrimary)
                    Spacer(Modifier.height(12.dp))
                    Text("${scanSummary.processed} / ${scanSummary.total}", color = FGTColors.TextSecondary)
                    TextButton(onClick = onCancelScan) { Text("Pause scan") }
                }
            }
        } else {
            LazyColumn(
                modifier = Modifier.fillMaxSize(),
                contentPadding = PaddingValues(16.dp),
                verticalArrangement = Arrangement.spacedBy(24.dp)
            ) {
                // Category Highlights
                item {
                    LazyRow(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                        items(smartAlbums.groupBy { it.folderPath.substringBefore("/") }.keys.toList()) { category ->
                            GlassContainer(
                                modifier = Modifier.clickable { selectedCategory = if (selectedCategory == category) null else category },
                                cornerRadius = 20.dp,
                                backgroundColor = FGTColors.BgGlass,
                                elevation = 10.dp,
                                sheen = false
                            ) {
                                Text(
                                    category,
                                    modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp),
                                    color = FGTColors.AccentPrimary,
                                    fontWeight = FontWeight.Bold
                                )
                            }
                        }
                    }
                }

                smartAlbums.filter { selectedCategory == null || it.folderPath.substringBefore("/") == selectedCategory }
                    .groupBy { it.folderPath.substringBefore("/") }.forEach { (cat, albums) ->
                    item {
                        Text(cat, style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold, color = FGTColors.TextPrimary)
                        Spacer(Modifier.height(12.dp))
                        LazyVerticalGrid(
                            columns = GridCells.Fixed(2),
                            modifier = Modifier.heightIn(max = 2000.dp),
                            horizontalArrangement = Arrangement.spacedBy(12.dp),
                            verticalArrangement = Arrangement.spacedBy(12.dp),
                            userScrollEnabled = false
                        ) {
                            items(albums) { album ->
                                ImmersiveAlbumCard(album, onAlbumClick)
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun ForYouUtilityItem(label: String, icon: androidx.compose.ui.graphics.vector.ImageVector, selected: Boolean, onClick: () -> Unit) {
    Column(
        horizontalAlignment = Alignment.CenterHorizontally,
        modifier = Modifier
            .clip(RoundedCornerShape(16.dp))
            .clickable { onClick() }
            .background(if (selected) FGTColors.AccentPrimary.copy(alpha = 0.1f) else FGTColors.BgSurface2)
            .padding(horizontal = 18.dp, vertical = 10.dp)
    ) {
        Icon(icon, contentDescription = label, tint = if (selected) FGTColors.AccentPrimary else FGTColors.TextPrimary, modifier = Modifier.size(24.dp))
        Spacer(Modifier.height(6.dp))
        Text(label, style = MaterialTheme.typography.labelSmall, color = FGTColors.TextPrimary)
    }
}

@Composable
private fun FederatedIntelligenceIndicator(isActive: Boolean) {
    val transition = rememberInfiniteTransition(label = "intel")
    val pulse by transition.animateFloat(
        initialValue = 0.55f,
        targetValue = 1f,
        animationSpec = infiniteRepeatable(tween(1200), RepeatMode.Reverse),
        label = "pulse"
    )
    Row(
        verticalAlignment = Alignment.CenterVertically,
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp, vertical = 4.dp)
    ) {
        Icon(
            Icons.Outlined.AutoAwesome,
            contentDescription = null,
            tint = if (isActive) FGTColors.AccentPrimary else FGTColors.TextSecondary,
            modifier = Modifier.size(20.dp).alpha(if (isActive) pulse else 1f)
        )
        Spacer(Modifier.width(10.dp))
        Text(
            if (isActive) "Indexing on this device" else "Local suggestions · confirm before creating folders",
            style = MaterialTheme.typography.labelMedium,
            color = FGTColors.TextSecondary
        )
    }
}

@Composable
fun ImmersiveAlbumCard(album: GalleryAlbum, onClick: (GalleryAlbum) -> Unit) {
    GlassContainer(
        modifier = Modifier
            .fillMaxWidth()
            .clickable { onClick(album) },
        cornerRadius = 24.dp
    ) {
        Box {
            AsyncImage(
                model = album.images.firstOrNull()?.uri,
                contentDescription = null,
                modifier = Modifier
                    .fillMaxWidth()
                    .aspectRatio(1f)
                    .clip(RoundedCornerShape(24.dp)),
                contentScale = ContentScale.Crop
            )
            // Frosted label strip over the photo (glass over imagery).
            Box(
                Modifier
                    .align(Alignment.BottomStart)
                    .fillMaxWidth()
                    .background(FGTColors.BgGlass)
                    .padding(14.dp)
            ) {
                Column {
                    Text(
                        album.tagName,
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.Bold,
                        color = FGTColors.TextPrimary
                    )
                    Text(
                        "${album.images.size} items",
                        style = MaterialTheme.typography.bodySmall,
                        color = FGTColors.TextSecondary
                    )
                }
            }
        }
    }
}
