package dev.aether.mobile;

import android.content.Context;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.view.View;
import android.widget.LinearLayout;
import android.widget.TextView;

/** AetherML Two-Register color palette and lightweight View styling primitives. */
final class AppTheme {
    static final int NAVY = 0xFF051120;
    static final int PAPER = 0xFFFAFBFD;
    static final int CARD = 0xFFFFFFFF;
    static final int SURFACE = 0xFFF2F5FA;
    static final int BORDER = 0xFFDCE3EE;
    static final int INK = 0xFF0B1626;
    static final int MUTED = 0xFF516075;
    static final int COBALT = 0xFF0D5EA8;
    static final int COBALT_SOFT = 0xFFE8F1FA;
    static final int VERMILION = 0xFFE0531F;
    static final int VERMILION_TEXT = 0xFFB83C12;
    static final int VERMILION_SOFT = 0xFFFCEEE8;
    static final int DANGER = 0xFFB8321A;
    static final int DANGER_SOFT = 0xFFFDECE9;

    static volatile int activeAccent = COBALT;
    static volatile int activeAccentSoft = COBALT_SOFT;
    static volatile int activeAccentOnPrimary = 0xFFFFFFFF;
    static volatile int activeAccentText = COBALT;

    private AppTheme() {}

    static void applyAccent(int accentArgb) {
        int opaque = 0xFF000000 | (accentArgb & 0xFFFFFF);
        if (opaque == COBALT) {
            activeAccent = COBALT;
            activeAccentSoft = COBALT_SOFT;
            activeAccentOnPrimary = 0xFFFFFFFF;
            activeAccentText = COBALT;
            return;
        }
        activeAccent = opaque;
        activeAccentSoft = StandaloneTheme.softTint(opaque);
        activeAccentOnPrimary = StandaloneTheme.readableTextOn(opaque);
        activeAccentText = StandaloneTheme.readableAccentTextOnLight(opaque);
    }

    static int dp(Context context, int value) {
        return Math.round(value * context.getResources().getDisplayMetrics().density);
    }

    static GradientDrawable rounded(Context context, int fill, int radiusDp) {
        GradientDrawable shape = new GradientDrawable();
        shape.setColor(fill);
        shape.setCornerRadius(dp(context, radiusDp));
        return shape;
    }

    static GradientDrawable bordered(Context context, int fill, int stroke, int strokeDp, int radiusDp) {
        GradientDrawable shape = rounded(context, fill, radiusDp);
        shape.setStroke(Math.max(1, dp(context, strokeDp)), stroke);
        return shape;
    }

    static TextView text(Context context, String value, int sizeSp, int color, boolean bold) {
        TextView view = new TextView(context);
        view.setText(value);
        view.setTextSize(sizeSp);
        view.setTextColor(color);
        if (bold) {
            view.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        }
        return view;
    }

    static TextView mono(Context context, String value, int sizeSp, int color, boolean bold) {
        TextView view = new TextView(context);
        view.setText(value);
        view.setTextSize(sizeSp);
        view.setTextColor(color);
        view.setTypeface(bold ? Typeface.create(Typeface.MONOSPACE, Typeface.BOLD) : Typeface.MONOSPACE);
        return view;
    }

    static TextView pill(Context context, String label, int fill, int textColor) {
        TextView view = text(context, label, 11, textColor, true);
        view.setBackground(rounded(context, fill, 999));
        view.setPadding(dp(context, 9), dp(context, 4), dp(context, 9), dp(context, 4));
        return view;
    }

    static View divider(Context context, int topMarginDp, int bottomMarginDp) {
        View line = new View(context);
        line.setBackgroundColor(BORDER);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, Math.max(1, dp(context, 1)));
        lp.setMargins(0, dp(context, topMarginDp), 0, dp(context, bottomMarginDp));
        line.setLayoutParams(lp);
        return line;
    }
}
