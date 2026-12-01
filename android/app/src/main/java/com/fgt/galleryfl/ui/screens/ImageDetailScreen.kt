package com.fgt.galleryfl.ui.screens

import android.widget.Toast
import androidx.activity.compose.BackHandler
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectVerticalDragGestures
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.Archive
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Edit
import androidx.compose.material.icons.filled.Favorite
import androidx.compose.material.icons.filled.MoreVert
import androidx.compose.material.icons.filled.Info
import androidx.compose.material.icons.filled.Share
import androidx.compose.material.icons.outlined.DeleteOutline
import androidx.compose.material.icons.outlined.Visibility
import androidx.compose.material.icons.outlined.VisibilityOff
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.scale
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import coil3.compose.AsyncImage
import com.fgt.galleryfl.data.local.AppDatabase
import com.fgt.galleryfl.data.local.GalleryImage
import com.fgt.galleryfl.data.local.GalleryRepository
import com.fgt.galleryfl.data.local.LocalFeedbackStore
import com.fgt.galleryfl.data.local.MediaStateEntity
import com.fgt.galleryfl.data.local.MediaStateStore
import com.fgt.galleryfl.data.local.PhotoActions
import com.fgt.galleryfl.data.local.RecordTagFeedbackUseCase
import com.fgt.galleryfl.data.ml.ClassificationPolicy
import com.fgt.galleryfl.data.ml.ThresholdResolver
import com.fgt.galleryfl.data.ml.ClassificationHead
import com.fgt.galleryfl.data.ml.FeatureExtractor
import com.fgt.galleryfl.data.ml.HeatmapGenerator
import com.fgt.galleryfl.data.taxonomy.TaxonomyConfig
import com.fgt.galleryfl.ui.theme.FGTColors
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlin.math.abs
import kotlin.math.min
import kotlin.math.roundToInt

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ImageDetailScreen(
    image: GalleryImage,
    onBack: () -> Unit,
    onDelete: (GalleryImage) -> Unit,
    featureExtractor: FeatureExtractor,
    activeWeights: List<FloatArray>?,
    onStateChanged: () -> Unit = {},
) {
    val context = LocalContext.current
    val density = LocalDensity.current
    val scope = rememberCoroutineScope()

    var showInfo by remember { mutableStateOf(false) }
    var showHeatmap by remember { mutableStateOf(false) }
    var heatmap by remember { mutableStateOf<Array<FloatArray>?>(null) }
    var predictedTag by remember { mutableStateOf<String?>(null) }
    var predictedClassIndex by remember { mutableStateOf(-1) }
    var showCorrectionDialog by remember { mutableStateOf(false) }
    var showDeleteConfirm by remember { mutableStateOf(false) }
    var showMenu by remember { mutableStateOf(false) }
    var feedbackRevision by remember { mutableIntStateOf(0) }
    var predictionStatus by remember { mutableStateOf("Unclassified") }
    BackHandler {
        when {
            showInfo -> showInfo = false
            showHeatmap -> showHeatmap = false
            else -> onBack()
        }
    }

    // For You organizational state: Favorites / Archive / Trash.
    var mediaState by remember { mutableStateOf<MediaStateEntity?>(null) }
    LaunchedEffect(image.uri) {
        mediaState = try {
            AppDatabase.getDatabase(context).mediaStateDao().getForUri(image.uri.toString())
        } catch (cancelled: CancellationException) { throw cancelled }
        catch (_: Exception) { null }
    }

    fun updateMediaState(action: suspend () -> Unit) = scope.launch {
        try {
            mediaState = withContext(Dispatchers.IO) {
                action()
                AppDatabase.getDatabase(context).mediaStateDao().getForUri(image.uri.toString())
            }
            onStateChanged()
        } catch (cancelled: CancellationException) { throw cancelled }
        catch (e: Exception) { Toast.makeText(context, "Could not save photo state", Toast.LENGTH_SHORT).show() }
    }
    fun toggleFavorite() = updateMediaState { MediaStateStore.toggleFavorite(context, image.uri.toString()) }
    fun toggleArchive() = updateMediaState { MediaStateStore.toggleArchived(context, image.uri.toString()) }
    fun toggleTrash() = updateMediaState { MediaStateStore.toggleTrashed(context, image.uri.toString()) }

    // Flick-to-dismiss state.
    val dragOffsetY = remember { mutableStateOf(0f) }
    var isDismissing by remember { mutableStateOf(false) }
    val dismissPx = with(density) { 150.dp.toPx() }
    val drag = dragOffsetY.value
    val bgAlpha = (1f - (abs(drag) / 800f)).coerceIn(0f, 1f)
    val scale = 1f - min(0.25f, abs(drag) / 800f)

    // Apply explicit feedback BEFORE inference. A rejection also persists and
    // cannot be undone by reopening the image or running another scan.
    LaunchedEffect(image.id, activeWeights, feedbackRevision) {
        predictedTag = null
        predictedClassIndex = -1
        val feedback = try { AppDatabase.getDatabase(context).feedbackDao().getFeedbackForImage(image.id) }
        catch (cancelled: CancellationException) { throw cancelled }
        catch (_: Exception) { predictionStatus = "Unclassified · saved categories unavailable"; return@LaunchedEffect }
        if (feedback != null) {
            if (feedback.isConfirmed && feedback.classIndex in TaxonomyConfig.modelTags.indices) {
                predictedClassIndex = feedback.classIndex
                predictedTag = TaxonomyConfig.modelTags[feedback.classIndex].name
                predictionStatus = "Saved category"
            } else predictionStatus = "Unclassified · previous tag removed"
            return@LaunchedEffect
        }
        val weights = activeWeights ?: run { predictionStatus = "Unclassified · set a category or sync a model"; return@LaunchedEffect }
        predictionStatus = "Checking category…"
        try {
            val result = withContext(Dispatchers.IO) {
                val bitmap = GalleryRepository(context).loadBitmap(image.uri) ?: error("Photo could not be decoded")
                try {
                    val head = ClassificationHead(TaxonomyConfig.NUM_CLASSES).apply { setWeightsFlat(weights) }
                    val probabilities = head.forward(featureExtractor.extractFeatures(bitmap).projection)
                    val thresholds = ThresholdResolver(LocalFeedbackStore(context)).getThresholdsForAllClasses(TaxonomyConfig.NUM_CLASSES)
                    ClassificationPolicy.select(probabilities, thresholds)?.let { it to probabilities[it] }
                } finally { bitmap.recycle() }
            }
            if (result == null) predictionStatus = "Unclassified · uncertain suggestion"
            else {
                predictedClassIndex = result.first
                predictedTag = TaxonomyConfig.modelTags[result.first].name
                predictionStatus = "Suggestion · score ${"%.2f".format(result.second)}"
            }
        } catch (cancelled: CancellationException) { throw cancelled }
        catch (e: Exception) { predictionStatus = "Unclassified · could not run inference" }
    }

    // Recompute the GradCAM-style heatmap only when the toggle is on.
    LaunchedEffect(showHeatmap, image.id, activeWeights) {
        if (!showHeatmap) {
            heatmap = null
            return@LaunchedEffect
        }
        if (activeWeights == null) return@LaunchedEffect
        withContext(Dispatchers.IO) {
            try {
                val repo = GalleryRepository(context)
                val bmp = repo.loadBitmap(image.uri) ?: return@withContext
                val features = try { featureExtractor.extractFeatures(bmp) } finally { bmp.recycle() }
                val numClasses = activeWeights[2].size / 256
                val head = ClassificationHead(numClasses)
                head.setWeightsFlat(activeWeights)
                val preds = head.forward(features.projection)
                val topClass = preds.indices.maxByOrNull { preds[it] } ?: -1
                val hm = HeatmapGenerator(head).generateHeatmap(features.spatialMap, topClass)
                withContext(Dispatchers.Main) { heatmap = hm }
            } catch (cancelled: CancellationException) { throw cancelled }
            catch (e: Exception) {
                withContext(Dispatchers.Main) {
                    showHeatmap = false
                    Toast.makeText(context, "Saliency unavailable for this photo", Toast.LENGTH_SHORT).show()
                }
            }
        }
    }

    Scaffold(
        containerColor = Color.Black.copy(alpha = bgAlpha.coerceIn(0f, 1f)),
        topBar = {
            TopAppBar(
                colors = TopAppBarDefaults.topAppBarColors(
                    containerColor = Color.Black.copy(alpha = 0.5f),
                    titleContentColor = Color.White,
                    navigationIconContentColor = Color.White,
                    actionIconContentColor = Color.White
                ),
                title = { Text(image.displayName, style = MaterialTheme.typography.titleMedium) },
                navigationIcon = {
                    IconButton(onClick = onBack) {
                        Icon(Icons.AutoMirrored.Filled.ArrowBack, contentDescription = "Back")
                    }
                },
                actions = {
                    IconButton(onClick = { PhotoActions.share(context, image) }) {
                        Icon(Icons.Default.Share, contentDescription = "Share")
                    }
                    IconButton(onClick = { toggleFavorite() }) {
                        Icon(Icons.Default.Favorite, contentDescription = "Toggle favorite",
                            tint = if (mediaState?.favorite == true) FGTColors.AccentPrimary else Color.White)
                    }
                    Box {
                        IconButton(onClick = { showMenu = true }) { Icon(Icons.Default.MoreVert, contentDescription = "More actions") }
                        DropdownMenu(expanded = showMenu, onDismissRequest = { showMenu = false }) {
                            DropdownMenuItem(text = { Text("Set category") }, onClick = { showMenu = false; showCorrectionDialog = true })
                            DropdownMenuItem(text = { Text("Photo info") }, onClick = { showMenu = false; showInfo = !showInfo })
                            DropdownMenuItem(text = { Text(if (mediaState?.archived == true) "Unarchive" else "Archive") }, onClick = { showMenu = false; toggleArchive() })
                            DropdownMenuItem(text = { Text(if (mediaState?.trashed == true) "Restore from app Trash" else "Move to app Trash") }, onClick = { showMenu = false; toggleTrash() })
                            DropdownMenuItem(text = { Text("Approximate saliency") }, enabled = activeWeights != null,
                                onClick = { showMenu = false; showHeatmap = !showHeatmap })
                            DropdownMenuItem(text = { Text("Delete from device…", color = FGTColors.Error) }, onClick = { showMenu = false; showDeleteConfirm = true })
                        }
                    }
                }
            )
        }
    ) { padding ->
        Box(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
                .offset { IntOffset(0, drag.roundToInt()) }
                .scale(scale, scale)
                .pointerInput(Unit) {
                    detectVerticalDragGestures(
                        onVerticalDrag = { _, dragAmount ->
                            if (!isDismissing) dragOffsetY.value += dragAmount
                        },
                        onDragCancel = { dragOffsetY.value = 0f },
                        onDragEnd = {
                            if (abs(dragOffsetY.value) > dismissPx) {
                                isDismissing = true
                                onBack()
                            } else {
                                dragOffsetY.value = 0f
                            }
                        }
                    )
                },
            contentAlignment = Alignment.Center
        ) {
            AsyncImage(
                model = image.uri,
                contentDescription = null,
                modifier = Modifier.fillMaxSize(),
                contentScale = ContentScale.Fit
            )

            // Approximate GradCAM overlay: a 7x7 grid coloured by the
            // HeatmapGenerator scores for the predicted class.
            if (showHeatmap && heatmap != null) {
                Box(Modifier.matchParentSize()) {
                    Column(Modifier.fillMaxSize()) {
                        for (y in 0..6) {
                            Row(Modifier.weight(1f).fillMaxWidth()) {
                                for (x in 0..6) {
                                    val v = (heatmap!![y][x] * 0.75f).coerceIn(0f, 0.85f)
                                    Box(
                                        Modifier
                                            .weight(1f)
                                            .fillMaxSize()
                                            .background(Color(1f, 1f, 1f, v))
                                    )
                                }
                            }
                        }
                    }
                }
            }

            if (showHeatmap && predictedTag != null) {
                Surface(
                    modifier = Modifier
                        .align(Alignment.TopCenter)
                        .padding(top = 8.dp),
                    color = FGTColors.AccentPrimary.copy(alpha = 0.9f),
                    contentColor = Color.White,
                    shape = MaterialTheme.shapes.small
                ) {
                    Text(
                        "Approximate saliency · not a verified explanation",
                        style = MaterialTheme.typography.bodyMedium,
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp)
                    )
                }
            }

            // Inline smart-tag chip with correction (user rejects -> local FL
            // correction is logged and the on-device model fine-tunes during the next FL round).
            run {
                Surface(
                    modifier = Modifier
                        .align(Alignment.BottomCenter)
                        .padding(bottom = 16.dp),
                    color = FGTColors.BgSurface.copy(alpha = 0.92f),
                    contentColor = FGTColors.TextPrimary,
                    shape = RoundedCornerShape(20.dp),
                    shadowElevation = 6.dp
                ) {
                    Row(
                        modifier = Modifier.padding(6.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text(
                            if (predictedTag != null) "$predictionStatus: $predictedTag" else predictionStatus,
                            style = MaterialTheme.typography.labelMedium,
                            fontWeight = FontWeight.Medium,
                            modifier = Modifier.weight(1f).padding(horizontal = 12.dp, vertical = 6.dp)
                        )
                        IconButton(onClick = { showCorrectionDialog = true }) {
                            Icon(
                                Icons.Default.Edit,
                                contentDescription = "Correct category",
                                tint = FGTColors.AccentPrimary,
                            )
                        }
                        if (predictedClassIndex >= 0) IconButton(
                            onClick = {
                                scope.launch(Dispatchers.IO) {
                                    try {
                                        val store = LocalFeedbackStore(context)
                                        val dao = AppDatabase.getDatabase(context).feedbackDao()
                                        RecordTagFeedbackUseCase(store, dao)
                                            .recordRejected(image.id, predictedClassIndex)
                                        withContext(Dispatchers.Main) {
                                            predictedClassIndex = -1
                                            predictedTag = null
                                            predictionStatus = "Unclassified · tag removed"
                                            feedbackRevision++
                                            onStateChanged()
                                            showCorrectionDialog = true
                                            Toast.makeText(
                                                context,
                                                "Tag removed. Use Correct category to provide a trusted label.",
                                                Toast.LENGTH_SHORT
                                            ).show()
                                        }
                                    } catch (cancelled: CancellationException) { throw cancelled }
                                    catch (e: Exception) {
                                        withContext(Dispatchers.Main) { Toast.makeText(context, "Could not save feedback", Toast.LENGTH_SHORT).show() }
                                    }
                                }
                            }
                        ) {
                            Icon(
                                Icons.Default.Close,
                                contentDescription = "Remove tag",
                                tint = FGTColors.Error
                            )
                        }
                    }
                }
            }

            if (showInfo) {
                Surface(
                    modifier = Modifier
                        .align(Alignment.BottomCenter)
                        .fillMaxWidth(),
                    color = Color.Black.copy(alpha = 0.8f),
                    contentColor = Color.White
                ) {
                    Column(modifier = Modifier.padding(24.dp)) {
                        Text("Info", style = MaterialTheme.typography.titleLarge)
                        Spacer(Modifier.height(8.dp))
                        Text("Path: ${image.uri.path}", style = MaterialTheme.typography.bodySmall)
                        Text("Date: ${java.util.Date(image.dateAdded * 1000)}", style = MaterialTheme.typography.bodySmall)
                    }
                }
            }
        }
    }

    if (showDeleteConfirm) AlertDialog(
        onDismissRequest = { showDeleteConfirm = false },
        title = { Text("Delete this photo from the device?") },
        text = { Text("This is different from app Trash. Device deletion may not be reversible.") },
        confirmButton = { TextButton(onClick = { showDeleteConfirm = false; onDelete(image) }) { Text("Delete", color = FGTColors.Error) } },
        dismissButton = { TextButton(onClick = { showDeleteConfirm = false }) { Text("Cancel") } },
    )
    if (showCorrectionDialog) {
        AlertDialog(
            onDismissRequest = { showCorrectionDialog = false },
            title = { Text("Correct category") },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    TaxonomyConfig.modelTags.forEachIndexed { classIndex, tag ->
                        TextButton(
                            onClick = {
                                val previousClass = predictedClassIndex
                                showCorrectionDialog = false
                                scope.launch(Dispatchers.IO) {
                                    try {
                                        val store = LocalFeedbackStore(context)
                                        val dao = AppDatabase.getDatabase(context).feedbackDao()
                                        RecordTagFeedbackUseCase(store, dao).recordCorrection(
                                            image.id,
                                            previousClass,
                                            classIndex,
                                        )
                                        withContext(Dispatchers.Main) {
                                            predictedClassIndex = classIndex
                                            predictedTag = tag.name
                                            predictionStatus = "Saved category"
                                            feedbackRevision++
                                            onStateChanged()
                                            Toast.makeText(
                                                context,
                                                "Category saved on this device. It overrides suggestions.",
                                                Toast.LENGTH_SHORT,
                                            ).show()
                                        }
                                    } catch (cancelled: CancellationException) { throw cancelled }
                                    catch (e: Exception) {
                                        withContext(Dispatchers.Main) { Toast.makeText(context, "Could not save feedback", Toast.LENGTH_SHORT).show() }
                                    }
                                }
                            },
                            modifier = Modifier.fillMaxWidth(),
                        ) {
                            Text(tag.name)
                        }
                    }
                }
            },
            confirmButton = {},
            dismissButton = {
                TextButton(onClick = { showCorrectionDialog = false }) { Text("Cancel") }
            },
        )
    }

}
