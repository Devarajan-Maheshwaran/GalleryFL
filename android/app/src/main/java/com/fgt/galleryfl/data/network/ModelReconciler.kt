package com.fgt.galleryfl.data.network

import java.util.concurrent.CancellationException

/** Read the authoritative version, never install a version taken from an event.
 * The caller serializes this operation with local training. A failed download or
 * atomic save does not mark a version as handled, so the next attempt can retry.
 */
internal class ModelReconciler<T>(private val versionOf: (T) -> Int) {
    suspend fun reconcile(
        load: () -> T?,
        latestVersion: suspend () -> Int,
        download: suspend () -> T,
        persist: suspend (T) -> Unit,
        retryDelay: suspend () -> Unit,
        forceDownload: Boolean = false,
    ): T {
        repeat(3) { attempt ->
            try {
                val installed = load()
                val available = latestVersion()
                require(available > 0) { "Invalid coordinator model version" }
                if (!forceDownload && installed != null && available <= versionOf(installed)) return installed
                val candidate = download()
                require(versionOf(candidate) >= available) { "Downloaded an expired model version" }
                val current = load()
                requireVersionFloor(installed?.let(versionOf), versionOf(candidate))
                requireVersionFloor(current?.let(versionOf), versionOf(candidate))
                if (current != null && versionOf(candidate) == versionOf(current)) return current
                persist(candidate)
                return candidate
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (error: Exception) {
                if (attempt == 2) throw error
                retryDelay()
            }
        }
        error("Unreachable reconciliation state")
    }

    companion object {
        fun requireVersionFloor(installed: Int?, candidate: Int) {
            require(candidate > 0 && (installed == null || candidate >= installed)) { "Refusing model version rollback" }
        }

        fun checkedDownloadVersion(
            format: String?, version: String?, backbone: String?, profile: String?,
            expectedBackbone: String, expectedProfile: String,
        ): Int {
            require(format == "full") { "Expected a full model checkpoint" }
            require(backbone != null && backbone == expectedBackbone) { "Missing or incompatible backbone identity" }
            require(profile != null && profile == expectedProfile) { "Missing or incompatible preprocessing identity" }
            return version?.toIntOrNull()?.takeIf { it > 0 } ?: error("Missing or invalid model version")
        }
    }
}

/** A completion is a read-only refresh hint for every connected client. Only a
 * matching training session may terminate this client's local training work.
 */
internal class SyncEventRouter(
    private val refresh: () -> Unit,
    private val trainingComplete: (String) -> Unit,
) {
    private var activeSessionId: String? = null

    fun connected() = refresh()

    @Synchronized
    fun updateRequested(sessionId: String) {
        require(sessionId.isNotBlank())
        activeSessionId = sessionId
    }

    @Synchronized
    fun completed(sessionId: String?, terminal: Boolean) {
        if (terminal && sessionId != null && sessionId == activeSessionId) {
            activeSessionId = null
            trainingComplete(sessionId)
        }
        refresh()
    }

    @Synchronized
    fun reset() { activeSessionId = null }
}
