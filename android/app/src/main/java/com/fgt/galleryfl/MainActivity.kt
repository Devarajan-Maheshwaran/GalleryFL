package com.fgt.galleryfl

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.*
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.*
import androidx.compose.material.icons.outlined.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.foundation.Image
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.graphics.ColorFilter
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.window.Dialog
import androidx.core.content.ContextCompat
import com.fgt.galleryfl.data.local.*
import com.fgt.galleryfl.data.ml.*
import com.fgt.galleryfl.data.network.*
import com.fgt.galleryfl.data.taxonomy.TaxonomyConfig
import com.fgt.galleryfl.ui.components.*
import com.fgt.galleryfl.ui.screens.*
import com.fgt.galleryfl.ui.theme.*
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import okhttp3.OkHttpClient
import java.util.UUID
import java.util.concurrent.TimeUnit

private data class ConnectionDetails(val serverUrl: String, val token: String)

private fun parseConnectionDetails(input: String, fallbackUrl: String): ConnectionDetails {
    val trimmed = input.trim()
    // Support new simple UX: pure 8-char token (server URL from prefs/default)
    // or legacy "IP:PORT@TOKEN" for compatibility
    val atIdx = trimmed.indexOf('@')
    return if (atIdx > 0) {
        val endpoint = trimmed.substring(0, atIdx).trim()
        val token = trimmed.substring(atIdx + 1).trim()
        val url = when {
            endpoint.isBlank() -> fallbackUrl
            endpoint.startsWith("http://") || endpoint.startsWith("https://") -> endpoint.removeSuffix("/")
            else -> "http://${endpoint.removeSuffix("/")}"
        }
        ConnectionDetails(url, token)
    } else {
        // pure token case
        val token = trimmed.uppercase()
        ConnectionDetails(fallbackUrl, token)
    }
}

class MainActivity : ComponentActivity() {
    private val httpClient = OkHttpClient.Builder()
        .pingInterval(20, TimeUnit.SECONDS)
        .build()
    private val wsClient = FGTWebSocketClient(httpClient)
    private val defaultServerUrl = "http://10.0.2.2:8000"
    private lateinit var clientId: String
    private lateinit var featureExtractor: FeatureExtractor

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        
        val prefs = getSharedPreferences("fgt_prefs", Context.MODE_PRIVATE)
        clientId = prefs.getString("client_id", null) ?: UUID.randomUUID().toString().also {
            prefs.edit().putString("client_id", it).apply()
        }
        
        featureExtractor = FeatureExtractor(this)
        setContent {
            GalleryFLTheme {
                MainScreen(wsClient, httpClient, defaultServerUrl, clientId, featureExtractor)
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        wsClient.disconnect()
        featureExtractor.close()
    }
}

@Composable
fun MainScreen(
    wsClient: FGTWebSocketClient,
    httpClient: OkHttpClient,
    defaultServerUrl: String,
    clientId: String,
    featureExtractor: FeatureExtractor,
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val prefs = remember { context.getSharedPreferences("fgt_prefs", Context.MODE_PRIVATE) }
    val repository = remember { GalleryRepository(context.applicationContext) }
    val indexer = remember { GalleryIndexer(context, featureExtractor) }
    val syncEngine = remember { GallerySyncEngine(context, httpClient, featureExtractor) }
    var model by remember { mutableStateOf<ModelSnapshot?>(null) }
    var selectedTab by rememberSaveable { mutableIntStateOf(0) }
    var selectedImageId by rememberSaveable { mutableStateOf<Long?>(null) }
    var searchQuery by rememberSaveable { mutableStateOf("") }
    var showFLDialog by remember { mutableStateOf(false) }
    var showOrganizeConfirm by remember { mutableStateOf(false) }
    var allPhotos by remember { mutableStateOf<List<GalleryImage>>(emptyList()) }
    var hiddenUris by remember { mutableStateOf<Set<String>>(emptySet()) }
    val visiblePhotos = remember(allPhotos, hiddenUris) { allPhotos.filter { it.uri.toString() !in hiddenUris } }
    var indexSnapshot by remember { mutableStateOf<GalleryIndexSnapshot?>(null) }
    var scanSummary by remember { mutableStateOf(IndexSummary()) }
    var refreshKey by remember { mutableIntStateOf(0) }
    var hasPermission by remember { mutableStateOf(hasPhotoPermission(context)) }
    var isScanning by remember { mutableStateOf(false) }
    var isOrganizing by remember { mutableStateOf(false) }
    var scanJob by remember { mutableStateOf<Job?>(null) }
    var syncJob by remember { mutableStateOf<Job?>(null) }
    var trainingJob by remember { mutableStateOf<Job?>(null) }
    var trainingRequest by remember { mutableStateOf<Pair<String, Int>?>(null) }
    val syncJobs = remember { mutableSetOf<Job>() }
    fun launchSync(block: suspend () -> Unit): Job {
        val job = scope.launch { block() }
        syncJobs.add(job)
        job.invokeOnCompletion { syncJobs.remove(job) }
        return job
    }
    var canUndo by remember { mutableStateOf(false) }
    var statusText by remember { mutableStateOf("Local gallery ready. Model sync is optional for browsing.") }
    var isConnected by remember { mutableStateOf(false) }
    var isTraining by remember { mutableStateOf(false) }
    var serverUrl by remember { mutableStateOf(prefs.getString("last_server_url", defaultServerUrl) ?: defaultServerUrl) }
    var token by remember { mutableStateOf(prefs.getString("last_access_token", "") ?: "") }
    var registeredId by remember { mutableStateOf(prefs.getString("last_registered_client_id", clientId) ?: clientId) }
    val snackbar = remember { SnackbarHostState() }
    LaunchedEffect(statusText) { if (statusText.contains("failed", ignoreCase = true)) snackbar.showSnackbar(statusText) }
    var pendingLegacyDeleteUri by rememberSaveable { mutableStateOf<String?>(null) }
    val selectedImage = allPhotos.firstOrNull { it.id == selectedImageId }
    val albums = indexSnapshot?.albums ?: emptyList()
    val filteredPhotos = remember(visiblePhotos, searchQuery, albums) {
        if (searchQuery.isBlank()) visiblePhotos else {
            val tagged = albums.filter { it.tagName.contains(searchQuery, ignoreCase = true) }
                .flatMap { it.images }.map { it.id }.toSet()
            visiblePhotos.filter { it.id in tagged || it.displayName.contains(searchQuery, ignoreCase = true) }
        }
    }

    val permissionLauncher = rememberLauncherForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) {
        hasPermission = hasPhotoPermission(context)
        refreshKey++
    }
    fun requestPhotoPermission() {
        val permissions = when {
            Build.VERSION.SDK_INT >= 34 -> arrayOf(Manifest.permission.READ_MEDIA_IMAGES, Manifest.permission.READ_MEDIA_VISUAL_USER_SELECTED)
            Build.VERSION.SDK_INT >= 33 -> arrayOf(Manifest.permission.READ_MEDIA_IMAGES)
            else -> arrayOf(Manifest.permission.READ_EXTERNAL_STORAGE)
        }
        permissionLauncher.launch(permissions)
    }
    val deleteLauncher = rememberLauncherForActivityResult(ActivityResultContracts.StartIntentSenderForResult()) { result ->
        if (result.resultCode == android.app.Activity.RESULT_OK) {
            scope.launch {
                try {
                    pendingLegacyDeleteUri?.let { uri ->
                        withContext(Dispatchers.IO) { context.contentResolver.delete(Uri.parse(uri), null, null) }
                    }
                    selectedImageId = null
                    refreshKey++
                } catch (e: Exception) { statusText = "Delete failed: ${e.localizedMessage}" }
                finally { pendingLegacyDeleteUri = null }
            }
        } else pendingLegacyDeleteUri = null
    }
    fun deleteImage(image: GalleryImage) {
        scope.launch {
            try {
                if (Build.VERSION.SDK_INT >= 30) {
                    val request = android.provider.MediaStore.createDeleteRequest(context.contentResolver, listOf(image.uri))
                    deleteLauncher.launch(androidx.activity.result.IntentSenderRequest.Builder(request.intentSender).build())
                } else {
                    withContext(Dispatchers.IO) { context.contentResolver.delete(image.uri, null, null) }
                    selectedImageId = null
                    refreshKey++
                }
            } catch (recoverable: android.app.RecoverableSecurityException) {
                pendingLegacyDeleteUri = image.uri.toString()
                deleteLauncher.launch(androidx.activity.result.IntentSenderRequest.Builder(recoverable.userAction.actionIntent.intentSender).build())
            } catch (e: Exception) { statusText = "Delete failed: ${e.localizedMessage}" }
        }
    }

    fun updateCollection(action: suspend () -> Unit) {
        scope.launch {
            try { action(); refreshKey++ }
            catch (cancelled: CancellationException) { throw cancelled }
            catch (e: Exception) { statusText = "Photo state update failed: ${e.localizedMessage}" }
        }
    }

    // Refresh on return from permission/settings/share and on MediaStore changes.
    // Selected-photo access is valid but explicitly is NOT a full-library grant.
    DisposableEffect(context) {
        val activity = context as? ComponentActivity
        val lifecycleObserver = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_RESUME) { hasPermission = hasPhotoPermission(context); refreshKey++ }
        }
        activity?.lifecycle?.addObserver(lifecycleObserver)
        val mediaObserver = object : android.database.ContentObserver(android.os.Handler(android.os.Looper.getMainLooper())) {
            override fun onChange(selfChange: Boolean) { refreshKey++ }
        }
        context.contentResolver.registerContentObserver(android.provider.MediaStore.Images.Media.EXTERNAL_CONTENT_URI, true, mediaObserver)
        onDispose {
            activity?.lifecycle?.removeObserver(lifecycleObserver)
            context.contentResolver.unregisterContentObserver(mediaObserver)
        }
    }
    LaunchedEffect(hasPermission, refreshKey) {
        if (!hasPermission) { allPhotos = emptyList(); indexSnapshot = null; return@LaunchedEffect }
        try {
            delay(150) // Coalesce MediaStore notifications from a batch copy.
            allPhotos = repository.fetchRecentImages()
            hiddenUris = (MediaStateStore.getTrashed(context) + MediaStateStore.getArchived(context)).toSet()
            canUndo = AppDatabase.getDatabase(context).operationLogDao().getLatestLog() != null
        } catch (cancelled: CancellationException) { throw cancelled }
        catch (e: Exception) { statusText = "Library refresh failed: ${e.localizedMessage}" }
    }
    LaunchedEffect(visiblePhotos, model?.identity, refreshKey) {
        try {
            indexSnapshot = indexer.snapshot(visiblePhotos, model?.identity ?: "no-model")
            if (!isScanning) scanSummary = indexSnapshot!!.summary
        } catch (cancelled: CancellationException) { throw cancelled }
        catch (e: Exception) { indexSnapshot = null; statusText = "Category restore failed: ${e.localizedMessage}" }
    }
    fun connect(url: String, accessToken: String) {
        if (syncJob?.isActive == true || trainingJob?.isActive == true) return
        statusText = "Connecting to coordinator…"
        syncJob = launchSync {
            try {
                val result = syncEngine.connect(url, accessToken, registeredId)
                model = result.model
                serverUrl = url
                token = accessToken
                registeredId = result.clientId
                wsClient.connect(url, result.clientId, accessToken)
            } catch (cancelled: CancellationException) { throw cancelled }
            catch (e: Exception) { isConnected = false; statusText = "Sync failed: ${e.localizedMessage}" }
        }
    }
    LaunchedEffect(Unit) {
        model = withContext(Dispatchers.IO) { ModelStateStore.load(context) }
        if (token.isNotBlank()) connect(serverUrl, token)
    }
    DisposableEffect(wsClient) {
        wsClient.onConnectionChanged = { connected, reason -> scope.launch {
            isConnected = connected
            if (!connected) {
                syncJobs.toList().forEach { it.cancel() }
                trainingRequest = null
                isTraining = false
            }
            statusText = if (connected) "Connected to coordinator" else reason?.let { "Connection lost: $it" } ?: "Disconnected; local gallery remains available"
        } }
        wsClient.onUpdateRequested = { round, config -> scope.launch {
            val requestedUrl = serverUrl
            val requestedToken = token
            val requestedClientId = registeredId
            val request = config.sessionId to round
            trainingRequest = request
            isTraining = true
            statusText = "Preparing round $round on this device…"
            trainingJob = launchSync {
                try {
                    val result = syncEngine.trainRound(requestedUrl, requestedToken, requestedClientId, round, config)
                    if (requestedUrl == serverUrl && result.model.version >= (model?.version ?: 0)) {
                        model = result.model
                        statusText = result.message
                    }
                } catch (cancelled: CancellationException) { throw cancelled }
                catch (e: Exception) { if (requestedUrl == serverUrl) statusText = "Round $round failed: ${e.localizedMessage}" }
                finally { if (trainingRequest == request) isTraining = false }
            }
        } }
        wsClient.onModelRefreshRequested = { scope.launch {
            val requestedUrl = serverUrl
            // This read-only job is not the training job. Session completion
            // must not cancel reconciliation for observers or late joiners.
            launchSync {
                try {
                    val latest = syncEngine.pull(requestedUrl)
                    if (requestedUrl == serverUrl && latest.version >= (model?.version ?: 0)) {
                        model = latest
                        statusText = "Global head v${latest.version} saved for offline use"
                    }
                } catch (cancelled: CancellationException) { throw cancelled }
                catch (e: Exception) {
                    if (requestedUrl == serverUrl) statusText = "Model refresh failed after retries: ${e.localizedMessage}; reconnect to retry"
                }
            }
        } }
        wsClient.onTrainingComplete = { sessionId -> scope.launch {
            // Recheck after dispatch to the UI: a replacement request may have
            // started since this completion was received on the socket thread.
            if (trainingRequest?.first == sessionId) {
                trainingJob?.cancel() // Never a connection or read-only refresh job.
                trainingRequest = null
                isTraining = false
            }
        } }
        onDispose {
            wsClient.onUpdateRequested = null
            wsClient.onModelRefreshRequested = null
            wsClient.onTrainingComplete = null
            wsClient.onConnectionChanged = null
            wsClient.disconnect()
        }
    }
    fun startScan() {
        val current = model
        if (current == null) { statusText = "Sync a model once before scanning. Manual categories work offline."; showFLDialog = true; return }
        if (isScanning || isOrganizing) return
        isScanning = true
        scanJob = scope.launch {
            try {
                val result = indexer.scan(visiblePhotos, current) { progress ->
                    scope.launch { scanSummary = progress }
                }
                if (model?.identity == current.identity) indexSnapshot = result
                statusText = "Scan complete: ${result.summary.description}"
            } catch (cancelled: CancellationException) { statusText = "Scan paused. Saved results will be reused."; throw cancelled }
            catch (e: Exception) { statusText = "Scan failed: ${e.localizedMessage}" }
            finally { isScanning = false; refreshKey++ }
        }
    }
    fun organizer() = OrganizeExecutor(context, AlbumCreator(context), AppDatabase.getDatabase(context))
    BackHandler(enabled = selectedImage == null && !showFLDialog && (selectedTab != 0 || searchQuery.isNotBlank())) {
        selectedTab = 0; searchQuery = ""
    }

    Box(Modifier.fillMaxSize()) {
        AppBackdrop(Modifier.fillMaxSize())
        Scaffold(
            containerColor = Color.Transparent,
            snackbarHost = { SnackbarHost(snackbar) },
            topBar = { if (selectedImage == null && selectedTab != 2) PhotosTopBar(searchQuery, { searchQuery = it }, isTraining) { showFLDialog = true } },
            bottomBar = { if (selectedImage == null) PhotosBottomNav(selectedTab) { selectedTab = it; searchQuery = "" } },
        ) { padding ->
            Column(Modifier.padding(padding)) {
                if (hasPermission && Build.VERSION.SDK_INT >= 34 &&
                    ContextCompat.checkSelfPermission(context, Manifest.permission.READ_MEDIA_IMAGES) != PackageManager.PERMISSION_GRANTED) {
                    TextButton(onClick = { requestPhotoPermission() }) { Text("Selected photos only · Manage access") }
                }
                if (!hasPermission) PermissionScreen { requestPhotoPermission() }
                else when (selectedTab) {
                    0 -> PhotosScreen(filteredPhotos, { selectedImageId = it.id }, onFavorite = { image -> updateCollection {
                        MediaStateStore.toggleFavorite(context, image.uri.toString())
                    } }, onTrash = { image -> updateCollection {
                        MediaStateStore.setTrashed(context, image.uri.toString(), true)
                    } })
                    1 -> ExploreScreen(
                        photos = allPhotos, smartAlbums = albums, isScanning = isScanning,
                        onScanClick = { startScan() }, onCancelScan = { scanJob?.cancel() },
                        onAlbumClick = { searchQuery = it.tagName; selectedTab = 0 },
                        onOrganizeClick = { showOrganizeConfirm = true },
                        onUndoClick = { scope.launch {
                            isOrganizing = true
                            try {
                                val done = organizer().undoLast()
                                statusText = if (done) "Last copy operation undone" else "Some copies could not be removed; retry Undo"
                            } catch (e: Exception) { statusText = "Undo failed: ${e.localizedMessage}" }
                            finally { isOrganizing = false; refreshKey++ }
                        } },
                        canUndo = canUndo, modelReady = model != null, onImageClick = { selectedImageId = it.id },
                        scanSummary = scanSummary, indexSnapshot = indexSnapshot, refreshKey = refreshKey,
                        isOrganizing = isOrganizing, statusText = statusText,
                    )
                    2 -> SearchScreen(visiblePhotos, albums) { selectedImageId = it.id }
                }
            }
        }
        selectedImage?.let { image -> key(image.uri) {
            ImageDetailScreen(image, onBack = { selectedImageId = null; refreshKey++ }, onDelete = { deleteImage(it) },
                featureExtractor = featureExtractor, activeWeights = model?.weights, onStateChanged = { refreshKey++ })
        } }
    }
    if (showOrganizeConfirm) AlertDialog(
        onDismissRequest = { showOrganizeConfirm = false },
        title = { Text("Create category folders?") },
        text = { Text("Copy only photos with a user-confirmed category into Pictures/FGT/. AI suggestions alone never create physical folders. Open a photo and set its category first. Originals are never rewritten. Copies use the source bytes Android exposes (location EXIF may be redacted); repeated copies are skipped and Undo removes created copies.") },
        confirmButton = { TextButton(onClick = {
            showOrganizeConfirm = false
            scope.launch {
                isOrganizing = true
                try {
                    val outcome = organizer().organize(albums)
                    statusText = if (outcome.totalCopied == 0 && outcome.failedCount == 0)
                        "No new copies: confirm categories first, or these photos are already organized."
                    else "Created ${outcome.totalCopied} copies in ${outcome.folders.size} folders" +
                        if (outcome.failedCount > 0) "; ${outcome.failedCount} copies failed" else ""
                } catch (e: Exception) { statusText = "Organize failed: ${e.localizedMessage}" }
                finally { isOrganizing = false; refreshKey++ }
            }
        }) { Text("Create copies") } },
        dismissButton = { TextButton(onClick = { showOrganizeConfirm = false }) { Text("Cancel") } },
    )
    if (showFLDialog) FLSyncDialog(
        statusText, isConnected, isTraining,
        initialCode = if (token.isBlank()) "" else "$serverUrl@$token",
        onDismiss = { showFLDialog = false },
        onConnect = { code -> val details = parseConnectionDetails(code, serverUrl); connect(details.serverUrl, details.token.uppercase()) },
        onDisconnect = {
            syncJobs.toList().forEach { it.cancel() }; wsClient.disconnect(); isTraining = false
            prefs.edit().remove("last_access_token").apply(); token = ""
        },
    )
}

private fun hasPhotoPermission(context: Context): Boolean = when {
    Build.VERSION.SDK_INT >= 34 -> ContextCompat.checkSelfPermission(context, Manifest.permission.READ_MEDIA_IMAGES) == PackageManager.PERMISSION_GRANTED ||
        ContextCompat.checkSelfPermission(context, Manifest.permission.READ_MEDIA_VISUAL_USER_SELECTED) == PackageManager.PERMISSION_GRANTED
    Build.VERSION.SDK_INT >= 33 -> ContextCompat.checkSelfPermission(context, Manifest.permission.READ_MEDIA_IMAGES) == PackageManager.PERMISSION_GRANTED
    else -> ContextCompat.checkSelfPermission(context, Manifest.permission.READ_EXTERNAL_STORAGE) == PackageManager.PERMISSION_GRANTED
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun PhotosTopBar(
    searchQuery: String,
    onSearchQueryChange: (String) -> Unit,
    isTraining: Boolean,
    onProfileClick: () -> Unit
) {
    TopAppBar(
        colors = TopAppBarDefaults.topAppBarColors(containerColor = Color.Transparent),
        title = {
            OutlinedTextField(
                value = searchQuery,
                onValueChange = onSearchQueryChange,
                modifier = Modifier
                    .fillMaxWidth()
                    .height(56.dp)
                    .padding(end = 16.dp),
                placeholder = { Text("Search tags or names", style = MaterialTheme.typography.bodyMedium) },
                leadingIcon = { Icon(Icons.Default.Search, contentDescription = null, tint = FGTColors.TextSecondary) },
                trailingIcon = {
                    if (searchQuery.isNotEmpty()) {
                        IconButton(onClick = { onSearchQueryChange("") }) {
                            Icon(Icons.Default.Close, contentDescription = "Clear")
                        }
                    }
                },
                shape = RoundedCornerShape(24.dp),
                colors = OutlinedTextFieldDefaults.colors(
                    unfocusedContainerColor = FGTColors.BgGlass,
                    focusedContainerColor = FGTColors.BgGlass,
                    unfocusedBorderColor = Color.Transparent,
                    focusedBorderColor = FGTColors.AccentPrimary
                )
            )
        },
        actions = {
            IconButton(onClick = onProfileClick) {
                Box(contentAlignment = Alignment.Center) {
                    Icon(
                        imageVector = Icons.Outlined.AccountCircle,
                        contentDescription = "Profile",
                        modifier = Modifier.size(32.dp),
                        tint = FGTColors.AccentPrimary
                    )
                    if (isTraining) {
                        CircularProgressIndicator(
                            modifier = Modifier.size(38.dp),
                            strokeWidth = 2.dp,
                            color = FGTColors.AccentPrimary
                        )
                    }
                }
            }
        }
    )
}

@Composable
fun PhotosBottomNav(selectedTab: Int, onTabSelected: (Int) -> Unit) {
    GlassContainer(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 24.dp, vertical = 16.dp)
            .height(68.dp),
        cornerRadius = 34.dp,
        backgroundColor = FGTColors.BgSurface.copy(alpha = 0.72f),
        borderColor = Color.White.copy(alpha = 0.65f),
        elevation = 24.dp
    ) {
        Row(
            modifier = Modifier.fillMaxSize(),
            horizontalArrangement = Arrangement.SpaceEvenly,
            verticalAlignment = Alignment.CenterVertically
        ) {
            val items = listOf(
                Icons.Default.Photo to "Photos",
                Icons.Default.Favorite to "For You",
                Icons.Default.Search to "Search"
            )
            items.forEachIndexed { index, (icon, label) ->
                val isSelected = selectedTab == index
                Column(
                    horizontalAlignment = Alignment.CenterHorizontally,
                    modifier = Modifier
                        .clip(RoundedCornerShape(18.dp))
                        .clickable { onTabSelected(index) }
                        .background(
                            if (isSelected) Color.White.copy(alpha = 0.6f) else Color.Transparent
                        )
                        .padding(horizontal = 14.dp, vertical = 8.dp)
                ) {
                    Icon(
                        imageVector = icon,
                        contentDescription = label,
                        tint = if (isSelected) FGTColors.AccentPrimary else FGTColors.TextSecondary,
                        modifier = Modifier.size(if (isSelected) 26.dp else 22.dp)
                    )
                    Spacer(Modifier.height(2.dp))
                    Text(
                        label,
                        style = MaterialTheme.typography.labelSmall,
                        color = if (isSelected) FGTColors.AccentPrimary else FGTColors.TextSecondary
                    )
                }
            }
        }
    }
}

@Composable
fun FLSyncDialog(
    statusText: String,
    isConnected: Boolean,
    isTraining: Boolean,
    initialCode: String = "",
    onDismiss: () -> Unit,
    onConnect: (String) -> Unit,
    onDisconnect: () -> Unit
) {
    var codeInput by remember { mutableStateOf(initialCode) }
    var codeError by remember { mutableStateOf<String?>(null) }

    fun tryConnect() {
        val code = codeInput.trim()
        if (code.isBlank()) {
            codeError = "Enter the 8-character access token"
            return
        }
        // Accept pure 8-char token OR legacy IP@TOKEN (extract token)
        val token = if (code.contains("@")) {
            code.substringAfter("@").trim().uppercase()
        } else {
            code.uppercase()
        }
        if (!AccessCodeGenerator.isValid(token)) {
            codeError = "Access token must be 8 characters (A-Z 2-9, no 0/O/1/I/L)."
            return
        }
        codeError = null
        onConnect(code)  // pass original input (parse handles both)
    }

    Dialog(onDismissRequest = onDismiss) {
        GlassContainer(
            modifier = Modifier.fillMaxWidth(0.92f),
            cornerRadius = 28.dp,
            backgroundColor = FGTColors.BgSurface.copy(alpha = 0.92f),
            borderColor = Color.White.copy(alpha = 0.6f),
            elevation = 30.dp
        ) {
            Column(Modifier.padding(24.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Image(
                        painter = painterResource(R.drawable.ic_aperture),
                        contentDescription = null,
                        modifier = Modifier.size(30.dp),
                        colorFilter = ColorFilter.tint(FGTColors.AccentPrimary)
                    )
                    Spacer(Modifier.width(12.dp))
                    Text(
                        "Model Sync",
                        style = MaterialTheme.typography.titleLarge,
                        fontWeight = FontWeight.Bold,
                        color = FGTColors.TextPrimary
                    )
                }
                Spacer(Modifier.height(16.dp))
                Text(
                    statusText,
                    style = MaterialTheme.typography.bodyMedium, color = FGTColors.TextSecondary
                )
                if (isTraining) {
                    Spacer(Modifier.height(12.dp))
                    LinearProgressIndicator(Modifier.fillMaxWidth(), color = FGTColors.AccentPrimary)
                }
                if (!isConnected) {
                    Spacer(Modifier.height(16.dp))
                    OutlinedTextField(
                        value = codeInput,
                        onValueChange = { codeInput = it; codeError = null },
                        label = { Text("Server address@token") },
                        placeholder = { Text("192.168.1.10:8000@ABCD2345") },
                        isError = codeError != null,
                        supportingText = codeError?.let { { Text(it, color = FGTColors.Error) } }
                            ?: {
                                Text(
                                    "Use address@token from the server. A token alone reuses the last address.",
                                    color = FGTColors.TextSecondary
                                )
                            },
                        singleLine = true,
                        modifier = Modifier.fillMaxWidth()
                    )
                }
                Spacer(Modifier.height(20.dp))
                Row(
                    Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.End
                ) {
                    if (!isConnected) {
                        Button(onClick = { tryConnect() }) { Text("Sync Now") }
                    } else {
                        TextButton(
                            onClick = onDisconnect,
                            colors = ButtonDefaults.textButtonColors(contentColor = FGTColors.Error)
                        ) { Text("Disconnect") }
                        Spacer(Modifier.width(8.dp))
                        TextButton(onClick = onDismiss) { Text("Done") }
                    }
                }
            }
        }
    }
}

@Composable
fun PermissionScreen(onRequest: () -> Unit) {
    EmptyState(
        title = "Allow access to your photos",
        message = "Grant full or selected-photo access. Browsing is local and does not need a server. Classification never uploads your images.",
        actionLabel = "Allow Access",
        onAction = onRequest
    )
}
