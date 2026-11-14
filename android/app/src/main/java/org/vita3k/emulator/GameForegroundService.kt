package org.vita3k.emulator

import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.util.Log
import androidx.core.app.NotificationCompat

/**
 * Keeps a running game out of Android's firing line while the app is backgrounded.
 */
class GameForegroundService : Service() {

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val titleId = intent?.getStringExtra(EXTRA_TITLE_ID).orEmpty()
        ensureNotificationChannel()
        try {
            val notification = buildNotification(titleId)
            if (Build.VERSION.SDK_INT >= 34) {
                startForeground(
                    NOTIFICATION_ID,
                    notification,
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE
                )
            } else {
                startForeground(NOTIFICATION_ID, notification)
            }
            GameForegroundServiceController.noteRunning(true, titleId)
        } catch (t: Throwable) {
            // ForegroundServiceStartNotAllowedException and friends: never take the app down over
            // a diagnostic/priority nicety.
            GameForegroundServiceController.noteFailure(t)
            stopSelfResult(startId)
            return START_NOT_STICKY
        }
        return START_NOT_STICKY
    }

    override fun onDestroy() {
        GameForegroundServiceController.noteRunning(false, "")
        super.onDestroy()
    }

    override fun onTaskRemoved(rootIntent: Intent?) {
        // the user swiped the task away - do not keep the process alive on its behalf
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
        super.onTaskRemoved(rootIntent)
    }

    private fun buildNotification(titleId: String) =
        NotificationCompat.Builder(this, NOTIFICATION_CHANNEL_ID)
            .setSmallIcon(R.mipmap.ic_launcher)
            .setContentTitle("Vita3K is running a game")
            .setContentText(if (titleId.isBlank()) "Emulation paused while in the background" else titleId)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setShowWhen(false)
            .setCategory(NotificationCompat.CATEGORY_SERVICE)
            .setPriority(NotificationCompat.PRIORITY_MIN)
            .build()

    private fun ensureNotificationChannel() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) {
            return
        }
        val manager = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        manager.createNotificationChannel(
            NotificationChannel(
                NOTIFICATION_CHANNEL_ID,
                "Game running",
                NotificationManager.IMPORTANCE_MIN
            ).apply {
                description = "Keeps a running game from being killed while Vita3K is in the background"
                setShowBadge(false)
            }
        )
    }

    companion object {
        const val EXTRA_TITLE_ID = "org.vita3k.emulator.extra.FGS_TITLE_ID"
        private const val NOTIFICATION_CHANNEL_ID = "game_running"
        private const val NOTIFICATION_ID = 0x318
        private const val TAG = "Vita3K-GameFGS"
    }
}

/**
 * Start/stop entry points, kept separate so Emulator.java can call them without touching Service
 * internals. Idempotent in both directions.
 */
object GameForegroundServiceController {

    /**
     * Code flag (standing rule: in-code constants, never env vars). Set false to go back to the
     * pre-seq-762 behaviour where a backgrounded game drops to adj 700 and can be reaped.
     */
    const val ENABLED = true

    @Volatile
    private var requested = false

    @Volatile
    private var running = false

    fun start(context: Context, titleId: String) {
        if (!ENABLED || requested) {
            return
        }
        requested = true
        val intent = Intent(context, GameForegroundService::class.java)
            .putExtra(GameForegroundService.EXTRA_TITLE_ID, titleId)
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                context.startForegroundService(intent)
            } else {
                context.startService(intent)
            }
            log("[GAMEFGS] foreground service requested for '$titleId' - a backgrounded game should now sit at oom_adj 200 instead of 700")
        } catch (t: Throwable) {
            requested = false
            noteFailure(t)
        }
    }

    fun stop(context: Context) {
        if (!requested) {
            return
        }
        requested = false
        try {
            context.stopService(Intent(context, GameForegroundService::class.java))
            log("[GAMEFGS] foreground service stopped")
        } catch (t: Throwable) {
            log("[GAMEFGS] stop failed: ${t.javaClass.simpleName}: ${t.message}")
        }
    }

    fun noteRunning(isRunning: Boolean, titleId: String) {
        running = isRunning
        if (isRunning) {
            log("[GAMEFGS] foreground service ACTIVE (specialUse) for '$titleId'")
        }
    }

    fun noteFailure(t: Throwable) {
        log("[GAMEFGS] could NOT start the foreground service: ${t.javaClass.simpleName}: ${t.message} - a backgrounded game stays at oom_adj 700 and may be lmkd-killed")
    }

    fun isRunning(): Boolean = running

    private fun log(text: String) {
        Log.i("Vita3K-GameFGS", text)
        try {
            if (NativeLib.isInitialized()) {
                NativeLib.logDiagnostics(text)
            }
        } catch (ignored: Throwable) {
        }
    }
}
