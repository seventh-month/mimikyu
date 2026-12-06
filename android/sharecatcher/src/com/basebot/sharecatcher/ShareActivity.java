package com.basebot.sharecatcher;

import android.app.Activity;
import android.content.Intent;
import android.os.Bundle;
import android.util.Log;

import java.io.File;
import java.io.FileOutputStream;

/** Receives text shared to "base_bot" (the game's layout link) and leaves it for adb to read:
 *  in logcat under the tag BaseBotShare, and in files/link.txt in the app's external folder. */
public class ShareActivity extends Activity {
    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        Intent in = getIntent();
        CharSequence text = in == null ? null : in.getCharSequenceExtra(Intent.EXTRA_TEXT);
        if (text != null) {
            String s = text.toString();
            Log.i("BaseBotShare", "LINK " + s.replace('\n', ' '));
            try {
                File dir = getExternalFilesDir(null);
                if (dir != null) {
                    FileOutputStream out = new FileOutputStream(new File(dir, "link.txt"));
                    out.write(s.getBytes("UTF-8"));
                    out.close();
                }
            } catch (Exception e) {
                Log.w("BaseBotShare", "couldn't write link.txt", e);
            }
        }
        finish();
    }
}
