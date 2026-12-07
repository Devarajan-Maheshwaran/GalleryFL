import com.fgt.galleryfl.data.network.ModelReconciler
import com.fgt.galleryfl.data.network.SyncEventRouter
import java.io.IOException
import java.util.concurrent.CancellationException
import kotlin.coroutines.Continuation
import kotlin.coroutines.EmptyCoroutineContext
import kotlin.coroutines.startCoroutine

/** Deterministic production state-machine tests; no Android or HTTP stubs.
 * Tiny version records are control-flow fixtures, not classifier/accuracy data.
 */
object SyncChecks {
    private data class Model(val version: Int)

    private fun <T> immediate(block: suspend () -> T): T {
        var outcome: Result<T>? = null
        block.startCoroutine(object : Continuation<T> {
            override val context = EmptyCoroutineContext
            override fun resumeWith(result: Result<T>) { outcome = result }
        })
        return checkNotNull(outcome) { "Fixture unexpectedly suspended" }.getOrThrow()
    }

    private class Client(installed: Int?, var remote: Int) {
        var disk = installed?.let(::Model)
        var downloads = 0
        var saves = 0
        var pauses = 0
        var finishes = 0
        var failDownloads = 0
        var failSaves = 0
        var cancelDownload = false
        var downloadedVersion: Int? = null
        var afterDownload: (() -> Unit)? = null
        var headers = mutableMapOf("format" to "full", "backbone" to "hash", "profile" to "legacy")
        private val reconciler = ModelReconciler<Model> { it.version }
        val events = SyncEventRouter(refresh = { refresh() }, trainingComplete = { finishes++ })

        fun refresh(force: Boolean = false): Int = immediate {
            reconciler.reconcile(
                load = { disk }, latestVersion = { remote },
                download = {
                    downloads++
                    if (cancelDownload) throw CancellationException("Cancelled fixture")
                    if (failDownloads-- > 0) throw IOException("Download fixture failure")
                    val v = ModelReconciler.checkedDownloadVersion(
                        headers["format"], (downloadedVersion ?: remote).toString(),
                        headers["backbone"], headers["profile"], "hash", "legacy",
                    )
                    afterDownload?.invoke()
                    Model(v)
                },
                persist = { candidate ->
                    if (failSaves-- > 0) throw IOException("Atomic-save fixture failure")
                    disk = candidate
                    saves++
                }, retryDelay = { pauses++ }, forceDownload = force,
            ).version
        }
    }

    fun run(): List<String> {
        val passed = mutableListOf<String>()
        fun scenario(name: String, test: () -> Unit) { test(); passed.add(name) }

        scenario("late_join_during_final_round") {
            val c = Client(null, 2)
            c.events.connected()
            check(c.disk?.version == 2)
            c.remote = 3
            c.events.completed("session-never-joined", terminal = true)
            check(c.disk?.version == 3 && c.finishes == 0 && c.downloads == 2)
        }
        scenario("connect_after_completion_without_original_event") {
            val c = Client(2, 3)
            c.events.connected()
            check(c.disk?.version == 3 && c.finishes == 0 && c.downloads == 1)
        }
        scenario("subscription_gap_and_reconnect_discover_missed_commits") {
            val c = Client(2, 3) // v3 committed after HTTP registration/download.
            c.events.connected() // No replay of the original completion event.
            check(c.disk?.version == 3)
            c.remote = 4 // Another commit while this client's socket was down.
            c.events.reset()
            c.events.connected()
            check(c.disk?.version == 4 && c.finishes == 0 && c.downloads == 2)
        }
        scenario("completion_without_matching_training_session") {
            val c = Client(2, 3)
            c.events.updateRequested("current")
            c.events.completed("different", terminal = true)
            check(c.disk?.version == 3 && c.finishes == 0)
            c.events.completed(null, terminal = true)
            check(c.finishes == 0)
            c.events.completed("current", terminal = true)
            check(c.finishes == 1)
        }
        scenario("older_notification_cannot_roll_back_newer_model") {
            val c = Client(7, 7)
            c.events.completed("old", terminal = true)
            c.remote = 6 // Even a stale status response cannot downgrade disk.
            c.events.completed("older", terminal = false)
            check(c.disk?.version == 7 && c.downloads == 0 && c.saves == 0)
        }
        scenario("duplicate_completion_is_idempotent") {
            val c = Client(2, 3)
            c.events.updateRequested("participating")
            repeat(3) { c.events.completed("participating", terminal = true) }
            check(c.disk?.version == 3 && c.downloads == 1 && c.saves == 1 && c.finishes == 1)
        }
        scenario("failed_download_retries_without_advancing_version") {
            val c = Client(2, 3).apply { failDownloads = 1 }
            c.events.completed("observer", terminal = true)
            check(c.disk?.version == 3 && c.downloads == 2 && c.pauses == 1 && c.saves == 1)
        }
        scenario("failed_download_can_retry_on_a_later_notification") {
            val c = Client(2, 3).apply { failDownloads = 3 }
            check(runCatching { c.events.completed("observer", terminal = true) }.isFailure)
            check(c.disk?.version == 2 && c.saves == 0 && c.downloads == 3)
            c.events.completed("observer", terminal = true)
            check(c.disk?.version == 3 && c.downloads == 4 && c.saves == 1)
        }
        scenario("participating_client_receives_round_and_terminal_completion") {
            val c = Client(2, 3)
            c.events.updateRequested("active")
            c.events.completed("active", terminal = false)
            check(c.disk?.version == 3 && c.finishes == 0)
            c.events.completed("active", terminal = true)
            check(c.finishes == 1 && c.downloads == 1)
        }
        scenario("stale_session_cannot_cancel_current_training") {
            val c = Client(2, 3)
            c.events.updateRequested("replacement")
            c.events.completed("expired", terminal = true)
            check(c.finishes == 0 && c.disk?.version == 3)
            c.events.completed("replacement", terminal = true)
            check(c.finishes == 1)
            check(runCatching { c.events.updateRequested("") }.isFailure)
        }
        scenario("deferred_terminal_callback_carries_its_original_session") {
            val pending = mutableListOf<String>()
            val router = SyncEventRouter(refresh = {}, trainingComplete = { pending.add(it) })
            router.updateRequested("previous")
            router.completed("previous", terminal = true)
            router.updateRequested("replacement")
            check(pending == listOf("previous"))
            router.completed("previous", terminal = true)
            check(pending == listOf("previous"))
            router.completed("replacement", terminal = true)
            check(pending == listOf("previous", "replacement"))
        }
        scenario("persisted_version_floor_survives_client_recreation") {
            val c = Client(7, 6)
            check(c.refresh() == 7)
            check(runCatching { c.refresh(force = true) }.isFailure)
            check(c.disk?.version == 7 && c.saves == 0)
        }
        scenario("missing_or_incompatible_download_headers_fail_closed") {
            for ((key, value) in listOf("format" to null, "backbone" to null, "profile" to null,
                                       "format" to "delta", "backbone" to "other", "profile" to "other")) {
                val c = Client(2, 3)
                if (value == null) c.headers.remove(key) else c.headers[key] = value
                check(runCatching { c.refresh() }.isFailure)
                check(c.disk?.version == 2 && c.saves == 0)
            }
            for (value in listOf(null, "", "bad", "0", "-1")) {
                check(runCatching {
                    ModelReconciler.checkedDownloadVersion("full", value, "hash", "legacy", "hash", "legacy")
                }.isFailure)
            }
        }
        scenario("download_older_than_announced_version_is_rejected") {
            val c = Client(2, 4).apply { downloadedVersion = 3 }
            check(runCatching { c.refresh() }.isFailure)
            check(c.disk?.version == 2 && c.saves == 0)
        }
        scenario("checkpoint_newer_than_version_query_is_accepted") {
            val c = Client(2, 3).apply { downloadedVersion = 4 }
            check(c.refresh() == 4 && c.disk?.version == 4 && c.saves == 1)
            c.events.completed("old", terminal = true)
            check(c.downloads == 1 && c.disk?.version == 4)
        }
        scenario("invalid_status_version_fails_without_download") {
            val c = Client(2, 0)
            check(runCatching { c.refresh() }.isFailure)
            check(c.disk?.version == 2 && c.downloads == 0 && c.saves == 0)
        }
        scenario("explicit_connect_still_validates_headers_at_same_version") {
            val c = Client(3, 3)
            c.headers.remove("backbone")
            check(runCatching { c.refresh(force = true) }.isFailure)
            check(c.disk?.version == 3 && c.downloads == 3 && c.saves == 0)
        }
        scenario("atomic_save_failure_is_retryable") {
            val c = Client(2, 3).apply { failSaves = 1 }
            check(c.refresh() == 3 && c.downloads == 2 && c.saves == 1 && c.pauses == 1)
        }
        scenario("version_floor_rechecked_at_persistence") {
            val c = Client(2, 3)
            c.afterDownload = { c.disk = Model(5) }
            check(c.refresh() == 5 && c.disk?.version == 5 && c.saves == 0)
        }
        scenario("cancellation_is_not_retried") {
            val c = Client(2, 3).apply { cancelDownload = true }
            check(runCatching { c.refresh() }.exceptionOrNull() is CancellationException)
            check(c.downloads == 1 && c.pauses == 0 && c.disk?.version == 2)
        }
        return passed
    }

    @JvmStatic
    fun main(args: Array<String>) { println(run().joinToString("\n")) }
}
