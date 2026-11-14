package org.vita3k.emulator

import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Watches the Android main looper and dumps the main thread's stack the moment it stops turning.
 */
object MainLooperWatchdog {

    const val ENABLED = true
    private const val PROBE_INTERVAL_MS = 500L
    private const val POLL_MS = 100L
    private val LADDER_MS = longArrayOf(1_000L, 2_000L, 4_000L, 7_000L, 9_000L)

    /** Stack frames to print per report. The interesting frames are always at the top. */
    private const val MAX_FRAMES = 28

    @Volatile
    private var started = false

    fun start() {
        if (!ENABLED || started) {
            return
        }
        val looper = Looper.getMainLooper() ?: return
        started = true
        val handler = Handler(looper)
        val thread = Thread({ loop(handler, looper) }, "Vita3K-LooperWatchdog")
        thread.isDaemon = true
        thread.start()
        log(
            "[WATCHDOG] main-looper watchdog armed: probe every $PROBE_INTERVAL_MS ms, reports at "
                + LADDER_MS.joinToString("/") + " ms (Android ANRs at 10000 ms)"
        )
    }

    private fun loop(handler: Handler, looper: Looper) {
        while (true) {
            try {
                val done = AtomicBoolean(false)
                val postedAt = SystemClock.uptimeMillis()
                if (!handler.post { done.set(true) }) {
                    log("[WATCHDOG] main looper is gone - watchdog stopping")
                    return
                }

                var rung = 0
                while (!done.get()) {
                    Thread.sleep(POLL_MS)
                    val waited = SystemClock.uptimeMillis() - postedAt
                    while (rung < LADDER_MS.size && waited >= LADDER_MS[rung]) {
                        report(looper, waited, rung + 1)
                        rung++
                    }
                }

                val total = SystemClock.uptimeMillis() - postedAt
                if (rung > 0) {
                    log("[WATCHDOG] main looper RECOVERED after $total ms (it was never ANR-killed this time)")
                }

                val idle = PROBE_INTERVAL_MS - total
                if (idle > 0) {
                    Thread.sleep(idle)
                }
            } catch (interrupted: InterruptedException) {
                return
            } catch (t: Throwable) {
                // never let the watchdog be the thing that kills the app
                log("[WATCHDOG] watchdog error: ${t.javaClass.simpleName}: ${t.message}")
                try {
                    Thread.sleep(PROBE_INTERVAL_MS)
                } catch (ignored: InterruptedException) {
                    return
                }
            }
        }
    }

    private fun report(looper: Looper, waited: Long, rung: Int) {
        val main = looper.thread
        log(
            "[WATCHDOG] *** MAIN LOOPER STALLED $waited ms *** (report $rung/${LADDER_MS.size}; "
                + "ANR kill at 10000 ms) main thread state=${main.state} name='${main.name}'"
                + " | SDL cur=${sdlState(true)} next=${sdlState(false)}"
                + " | gameFGS=${GameForegroundServiceController.isRunning()}"
        )

        val frames: Array<StackTraceElement> = try {
            main.stackTrace
        } catch (t: Throwable) {
            emptyArray()
        }
        if (frames.isEmpty()) {
            log("[WATCHDOG]   (main thread stack unavailable)")
            return
        }
        val shown = if (frames.size < MAX_FRAMES) frames.size else MAX_FRAMES
        for (i in 0 until shown) {
            log("[WATCHDOG]   #$i ${frames[i]}")
        }
        if (frames.size > shown) {
            log("[WATCHDOG]   ... ${frames.size - shown} more frames")
        }
    }

    private fun sdlState(current: Boolean): String = try {
        val state = if (current) {
            org.libsdl.app.SDLActivity.mCurrentNativeState
        } else {
            org.libsdl.app.SDLActivity.mNextNativeState
        }
        state?.toString() ?: "null"
    } catch (t: Throwable) {
        "?"
    }

    private fun log(text: String) {
        Log.w("Vita3K-Watchdog", text)
        try {
            if (NativeLib.isInitialized()) {
                NativeLib.logDiagnostics(text)
            }
        } catch (ignored: Throwable) {
        }
    }
}
