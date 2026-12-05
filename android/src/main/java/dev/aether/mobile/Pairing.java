package dev.aether.mobile;

import android.graphics.Bitmap;
import android.net.Uri;
import com.google.zxing.BinaryBitmap;
import com.google.zxing.DecodeHintType;
import com.google.zxing.NotFoundException;
import com.google.zxing.PlanarYUVLuminanceSource;
import com.google.zxing.RGBLuminanceSource;
import com.google.zxing.common.GlobalHistogramBinarizer;
import com.google.zxing.common.HybridBinarizer;
import com.google.zxing.qrcode.QRCodeReader;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.URI;
import java.security.GeneralSecurityException;
import java.security.MessageDigest;
import java.security.cert.CertificateException;
import java.security.cert.X509Certificate;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import javax.net.ssl.HttpsURLConnection;
import javax.net.ssl.SSLContext;
import javax.net.ssl.TrustManager;
import javax.net.ssl.X509TrustManager;

final class Pairing {
    static final long BUNDLE_LIMIT = 128L * 1024 * 1024;
    private final URI url;
    private final String certificate;
    private final String checksum;
    final String projectName;
    final String projectVersion;
    final String requiredRuntime;

    private Pairing(URI url, String certificate, String checksum, String projectName, String projectVersion, String requiredRuntime) {
        this.url = url;
        this.certificate = certificate;
        this.checksum = checksum;
        this.projectName = projectName;
        this.projectVersion = projectVersion;
        this.requiredRuntime = requiredRuntime;
    }

    String computer() {
        return url.getHost();
    }

    static Pairing parse(String code) throws IOException {
        if (code == null || code.length() > 2560) {
            throw new IOException("Scan an Aether project QR code.");
        }
        if (code.startsWith("https://")) {
            int hashIndex = code.indexOf("#aether://import?");
            if (hashIndex >= 0) {
                code = code.substring(hashIndex + 1);
            }
        }
        if (code.length() > 2048) {
            throw new IOException("Scan an Aether project QR code.");
        }
        try {
            Uri link = Uri.parse(code);
            boolean hasRuntime = link.getQueryParameterNames().contains("runtime");
            if (!"aether".equals(link.getScheme()) || !"import".equals(link.getAuthority())
                    || (link.getPath() != null && !link.getPath().isEmpty())
                    || link.getFragment() != null
                    || link.getQueryParameterNames().size() != (hasRuntime ? 6 : 5)) {
                throw new IllegalArgumentException();
            }
            URI url = URI.create(parameter(link, "url"));
            String pin = parameter(link, "pin");
            String hash = parameter(link, "sha256");
            String name = parameter(link, "name");
            String version = parameter(link, "version");
            String runtime = hasRuntime ? parameter(link, "runtime") : null;
            if (!"https".equals(url.getScheme()) || !isPrivateAddress(url.getHost())
                    || url.getPort() < 1 || url.getPort() > 65535 || url.getUserInfo() != null
                    || url.getRawQuery() != null || url.getRawFragment() != null
                    || !url.getRawPath().matches("/bundle/[A-Za-z0-9_-]{32}")
                    || !hexDigest(pin) || !hexDigest(hash)
                    || !displayText(name) || !displayText(version)
                    || (runtime != null && !runtime.matches("[a-z][a-z0-9-]{0,63}@[0-9][A-Za-z0-9.+-]{0,31}"))) {
                throw new IllegalArgumentException();
            }
            return new Pairing(url, pin, hash, name, version, runtime);
        } catch (RuntimeException error) {
            throw new IOException("This isn't a valid Aether project QR code.", error);
        }
    }

    private static String parameter(Uri link, String name) {
        List<String> values = link.getQueryParameters(name);
        if (values.size() != 1) {
            throw new IllegalArgumentException();
        }
        return values.get(0);
    }

    private static boolean displayText(String value) {
        return !value.trim().isEmpty() && !value.matches("(?s).*[\\p{Cntrl}\\u0085\\u2028-\\u202E\\u2066-\\u2069].*");
    }

    private static boolean isPrivateAddress(String host) {
        if (host == null || !host.matches("(0|[1-9][0-9]{0,2})(\\.(0|[1-9][0-9]{0,2})){3}")) {
            return false;
        }
        String[] parts = host.split("\\.");
        for (String part : parts) {
            if (Integer.parseInt(part) > 255) {
                return false;
            }
        }
        int first = Integer.parseInt(parts[0]);
        int second = Integer.parseInt(parts[1]);
        return first == 10 || first == 127 || (first == 192 && second == 168)
                || (first == 172 && second >= 16 && second <= 31);
    }

    static boolean hexDigest(String value) {
        return value != null && value.matches("[0-9a-f]{64}");
    }

    static MessageDigest sha256() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (GeneralSecurityException error) {
            throw new IllegalStateException(error);
        }
    }

    static String hex(byte[] bytes) {
        StringBuilder value = new StringBuilder(bytes.length * 2);
        for (byte element : bytes) {
            value.append(Character.forDigit((element >> 4) & 15, 16));
            value.append(Character.forDigit(element & 15, 16));
        }
        return value.toString();
    }

    void download(File target) throws Exception {
        SSLContext context = SSLContext.getInstance("TLS");
        context.init(null, new TrustManager[] { new X509TrustManager() {
            public void checkClientTrusted(X509Certificate[] chain, String type) throws CertificateException {
                throw new CertificateException("Client certificates are unsupported.");
            }

            public void checkServerTrusted(X509Certificate[] chain, String type) throws CertificateException {
                if (chain == null || chain.length != 1
                        || !certificate.equals(hex(sha256().digest(chain[0].getEncoded())))) {
                    throw new CertificateException("The computer certificate differs from the QR code.");
                }
                chain[0].checkValidity();
            }

            public X509Certificate[] getAcceptedIssuers() {
                return new X509Certificate[0];
            }
        } }, null);
        HttpsURLConnection connection = (HttpsURLConnection) url.toURL().openConnection();
        connection.setSSLSocketFactory(context.getSocketFactory());
        connection.setInstanceFollowRedirects(false);
        connection.setConnectTimeout(8000);
        connection.setReadTimeout(15000);
        connection.setRequestProperty("Accept-Encoding", "identity");
        try {
            if (connection.getResponseCode() != 200) {
                throw new IOException("The project link is unavailable. Generate a new QR code.");
            }
            long expected = connection.getContentLengthLong();
            if (expected < 1 || expected > BUNDLE_LIMIT) {
                throw new IOException("The project exceeds the pilot download limit or has no file size.");
            }
            MessageDigest digest = sha256();
            try (InputStream input = connection.getInputStream();
                    FileOutputStream output = new FileOutputStream(target)) {
                long deadline = android.os.SystemClock.elapsedRealtime() + 30 * 60_000L;
                long count = copy(input, output, digest, expected, deadline);
                if (count != expected || !checksum.equals(hex(digest.digest()))) {
                    throw new IOException("The downloaded bundle did not match the QR code.");
                }
            }
        } finally {
            connection.disconnect();
        }
    }

    static long copy(InputStream input, FileOutputStream output, MessageDigest digest, long limit)
            throws IOException {
        return copy(input, output, digest, limit, Long.MAX_VALUE);
    }

    private static long copy(InputStream input, FileOutputStream output, MessageDigest digest, long limit, long deadline)
            throws IOException {
        byte[] buffer = new byte[65536];
        long total = 0;
        int count;
        while ((count = input.read(buffer)) != -1) {
            if (deadline != Long.MAX_VALUE && android.os.SystemClock.elapsedRealtime() >= deadline) {
                throw new java.net.SocketTimeoutException("Project download timed out.");
            }
            total += count;
            if (total > limit) {
                throw new IOException("The file exceeds its allowed size.");
            }
            if (digest != null) {
                digest.update(buffer, 0, count);
            }
            if (output != null) {
                output.write(buffer, 0, count);
            }
        }
        return total;
    }

    static String decode(Bitmap image) throws Exception {
        int width = image.getWidth();
        int height = image.getHeight();
        int[] pixels = new int[width * height];
        image.getPixels(pixels, 0, width, 0, 0, width, height);
        RGBLuminanceSource source = new RGBLuminanceSource(width, height, pixels);
        QRCodeReader reader = new QRCodeReader();
        Map<DecodeHintType, Object> pure = Collections.singletonMap(DecodeHintType.PURE_BARCODE, Boolean.TRUE);
        Map<DecodeHintType, Object> harder = Collections.singletonMap(DecodeHintType.TRY_HARDER, Boolean.TRUE);
        try {
            return reader.decode(new BinaryBitmap(new HybridBinarizer(source)), pure).getText();
        } catch (NotFoundException ignored) {
            try {
                return reader.decode(new BinaryBitmap(new HybridBinarizer(source)), harder).getText();
            } catch (NotFoundException fallbackIgnored) {
                return reader.decode(new BinaryBitmap(new GlobalHistogramBinarizer(source)), harder).getText();
            }
        }
    }

    static String decode(byte[] pixels, int width, int height) throws Exception {
        PlanarYUVLuminanceSource source = new PlanarYUVLuminanceSource(
                pixels, width, height, 0, 0, width, height, false);
        QRCodeReader reader = new QRCodeReader();
        try {
            return reader.decode(new BinaryBitmap(new HybridBinarizer(source))).getText();
        } catch (NotFoundException ignored) {
            return reader.decode(
                    new BinaryBitmap(new HybridBinarizer(source)),
                    Collections.singletonMap(DecodeHintType.TRY_HARDER, Boolean.TRUE)
            ).getText();
        }
    }
}
