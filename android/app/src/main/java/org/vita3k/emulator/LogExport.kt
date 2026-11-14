package org.vita3k.emulator

import android.content.ClipData
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.media.MediaScannerConnection
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import androidx.core.content.FileProvider
import java.io.File
import java.io.IOException
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Copies of the current log for the user: saved into the public Downloads folder, or sent through the share sheet.
 */
object LogExport {
    class NoLogException : IOException("no log file")
    class NoStorageAccessException : IOException("no storage access")

    private const val MIME_TYPE = "text/plain"
    private const val SHARE_FOLDER = "shared_logs"

    /** vita3k_2026-11-12_17-45-03.log */
    fun fileName(now: Date = Date()): String =
        "vita3k_" + SimpleDateFormat("yyyy-MM-dd_HH-mm-ss", Locale.US).format(now) + ".log"

    private fun currentLog(): File {
        val path = NativeLib.flushLogFile()
        val file = File(path)
        if (path.isEmpty() || !file.isFile)
            throw NoLogException()
        return file
    }

    fun saveToDownloads(context: Context): String {
        val source = currentLog()
        val name = fileName()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val resolver = context.contentResolver
            val values = ContentValues().apply {
                put(MediaStore.MediaColumns.DISPLAY_NAME, name)
                put(MediaStore.MediaColumns.MIME_TYPE, MIME_TYPE)
                put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS)
                put(MediaStore.MediaColumns.IS_PENDING, 1)
            }
            val uri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
                ?: throw IOException("Downloads refused a new file")
            try {
                val output = resolver.openOutputStream(uri) ?: throw IOException("cannot write to Downloads")
                output.use { out -> source.inputStream().use { it.copyTo(out) } }
                values.clear()
                values.put(MediaStore.MediaColumns.IS_PENDING, 0)
                resolver.update(uri, values, null, null)
            } catch (e: Exception) {
                resolver.delete(uri, null, null)
                throw e
            }
        } else {
            if (!StorageAccess.hasStorageAccess(context))
                throw NoStorageAccessException()
            @Suppress("DEPRECATION")
            val folder = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS)
            if (!folder.isDirectory && !folder.mkdirs())
                throw IOException("cannot create ${folder.path}")
            val target = File(folder, name)
            source.copyTo(target, overwrite = true)
            MediaScannerConnection.scanFile(context, arrayOf(target.path), arrayOf(MIME_TYPE), null)
        }
        return name
    }

    fun shareIntent(context: Context, title: CharSequence): Intent {
        val source = currentLog()
        val folder = File(context.cacheDir, SHARE_FOLDER)
        if (!folder.isDirectory && !folder.mkdirs())
            throw IOException("cannot create ${folder.path}")
        // only the newest copy is kept
        folder.listFiles()?.forEach { it.delete() }
        val copy = File(folder, fileName())
        source.copyTo(copy, overwrite = true)
        val uri = FileProvider.getUriForFile(context, "${context.packageName}.logs", copy)
        val send = Intent(Intent.ACTION_SEND)
            .setType(MIME_TYPE)
            .putExtra(Intent.EXTRA_STREAM, uri)
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        send.clipData = ClipData.newRawUri(copy.name, uri)
        return Intent.createChooser(send, title)
    }
}
