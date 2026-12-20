package dev.aether.mobile;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.Closeable;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.math.BigInteger;
import java.nio.charset.StandardCharsets;
import java.security.GeneralSecurityException;
import java.security.KeyFactory;
import java.security.KeyPair;
import java.security.KeyPairGenerator;
import java.security.MessageDigest;
import java.security.PrivateKey;
import java.security.PublicKey;
import java.security.SecureRandom;
import java.security.Signature;
import java.security.cert.CertificateFactory;
import java.security.spec.ECGenParameterSpec;
import java.security.spec.PKCS8EncodedKeySpec;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Calendar;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.TimeZone;
import java.util.zip.CRC32;
import java.util.zip.Deflater;
import java.util.zip.ZipEntry;
import java.util.zip.ZipFile;

/**
 * Pure-Java 4KB/16KB-aligned ZIP builder and APK Signature Scheme v2 signer (ECDSA P-256 + SHA-256).
 * Compatible with Android 7.0+ (API 24+) and Android 15 16KB native library page alignment.
 */
final class ApkV2Signer {
    private static final int SIG_ECDSA_SHA256 = 0x0201;
    private static final int APK_SIGNATURE_SCHEME_V2_BLOCK_ID = 0x7109871a;
    private static final int CHUNK_SIZE = 1024 * 1024;
    private static final byte[] APK_SIG_BLOCK_MAGIC = "APK Sig Block 42".getBytes(StandardCharsets.US_ASCII);

    // OID 1.2.840.10045.4.3.2 (ecdsaWithSHA256)
    private static final byte[] OID_ECDSA_WITH_SHA256 = new byte[] {
            0x06, 0x08, 0x2a, (byte) 0x86, 0x48, (byte) 0xce, 0x3d, 0x04, 0x03, 0x02
    };
    // OID 2.5.4.3 (commonName)
    private static final byte[] OID_COMMON_NAME = new byte[] {
            0x06, 0x03, 0x55, 0x04, 0x03
    };

    private ApkV2Signer() {}

    static final class SigningIdentity {
        final PrivateKey privateKey;
        final byte[] certDer;
        final byte[] publicKeySpkiDer;

        SigningIdentity(PrivateKey privateKey, byte[] certDer, byte[] publicKeySpkiDer) {
            this.privateKey = privateKey;
            this.certDer = certDer;
            this.publicKeySpkiDer = publicKeySpkiDer;
        }
    }

    static final class ZipLayout {
        final long cdOffset;
        final long eocdOffset;
        final long totalLength;

        ZipLayout(long cdOffset, long eocdOffset, long totalLength) {
            this.cdOffset = cdOffset;
            this.eocdOffset = eocdOffset;
            this.totalLength = totalLength;
        }
    }

    static synchronized SigningIdentity loadOrCreateIdentity(File keyFile, File certFile)
            throws GeneralSecurityException, IOException {
        if (keyFile.isFile() && certFile.isFile()) {
            try {
                byte[] pkcs8 = readAll(keyFile);
                byte[] certDer = readAll(certFile);
                KeyFactory kf = KeyFactory.getInstance("EC");
                PrivateKey privateKey = kf.generatePrivate(new PKCS8EncodedKeySpec(pkcs8));
                java.security.cert.Certificate cert = CertificateFactory.getInstance("X.509")
                        .generateCertificate(new ByteArrayInputStream(certDer));
                PublicKey pub = cert.getPublicKey();
                if (verifyKeyMatchesPublicKey(privateKey, pub)) {
                    restrictOwnerOnly(keyFile);
                    return new SigningIdentity(privateKey, certDer, pub.getEncoded());
                }
            } catch (GeneralSecurityException | IOException ignored) {
                // Regenerate cleanly if persisted identity was corrupted or mismatched.
            }
        }
        KeyPairGenerator kpg = KeyPairGenerator.getInstance("EC");
        kpg.initialize(new ECGenParameterSpec("secp256r1"), new SecureRandom());
        KeyPair pair = kpg.generateKeyPair();
        byte[] certDer = generateSelfSignedCert(pair, "AetherML Standalone");
        File parent = keyFile.getParentFile();
        if (parent != null) {
            if (!parent.isDirectory() && !parent.mkdirs()) {
                throw new IOException("Could not create signing key directory.");
            }
            restrictOwnerOnly(parent);
        }
        writeBytesAtomic(keyFile, pair.getPrivate().getEncoded(), true);
        writeBytesAtomic(certFile, certDer, false);
        return new SigningIdentity(pair.getPrivate(), certDer, pair.getPublic().getEncoded());
    }

    private static boolean verifyKeyMatchesPublicKey(PrivateKey privateKey, PublicKey publicKey) {
        try {
            byte[] probe = "aetherml-key-probe".getBytes(StandardCharsets.UTF_8);
            Signature signer = Signature.getInstance("SHA256withECDSA");
            signer.initSign(privateKey);
            signer.update(probe);
            byte[] sig = signer.sign();
            Signature verifier = Signature.getInstance("SHA256withECDSA");
            verifier.initVerify(publicKey);
            verifier.update(probe);
            return verifier.verify(sig);
        } catch (GeneralSecurityException error) {
            return false;
        }
    }

    private static byte[] encodeAsn1Time(Date date) throws IOException {
        Calendar utc = Calendar.getInstance(TimeZone.getTimeZone("UTC"), Locale.US);
        utc.setTime(date);
        int year = utc.get(Calendar.YEAR);
        if (year >= 1950 && year <= 2049) {
            SimpleDateFormat fmt = new SimpleDateFormat("yyMMddHHmmss'Z'", Locale.US);
            fmt.setTimeZone(TimeZone.getTimeZone("UTC"));
            return derTlv(0x17, fmt.format(date).getBytes(StandardCharsets.US_ASCII));
        }
        SimpleDateFormat fmt = new SimpleDateFormat("yyyyMMddHHmmss'Z'", Locale.US);
        fmt.setTimeZone(TimeZone.getTimeZone("UTC"));
        return derTlv(0x18, fmt.format(date).getBytes(StandardCharsets.US_ASCII));
    }

    static byte[] generateSelfSignedCert(KeyPair pair, String commonName) throws GeneralSecurityException, IOException {
        byte[] sigAlg = derSequence(OID_ECDSA_WITH_SHA256);
        byte[] cnBytes = commonName.getBytes(StandardCharsets.UTF_8);
        byte[] atv = derSequence(concat(OID_COMMON_NAME, derTlv(0x0c, cnBytes)));
        byte[] name = derSequence(derTlv(0x31, atv));

        byte[] serialBytes = new byte[16];
        new SecureRandom().nextBytes(serialBytes);
        serialBytes[0] &= 0x7F;
        if (serialBytes[0] == 0) serialBytes[0] = 0x01;
        byte[] serial = derTlv(0x02, new BigInteger(1, serialBytes).toByteArray());

        byte[] version = derTlv(0xA0, derTlv(0x02, new byte[] {0x02})); // v3
        long nowMs = System.currentTimeMillis();
        Date notBefore = new Date(nowMs - 86_400_000L);
        Calendar afterCal = Calendar.getInstance(TimeZone.getTimeZone("UTC"), Locale.US);
        afterCal.setTimeInMillis(nowMs);
        afterCal.add(Calendar.YEAR, 25);
        byte[] validity = derSequence(concat(encodeAsn1Time(notBefore), encodeAsn1Time(afterCal.getTime())));
        byte[] spki = pair.getPublic().getEncoded();

        byte[] tbs = derSequence(concat(version, serial, sigAlg, name, validity, name, spki));
        Signature signer = Signature.getInstance("SHA256withECDSA");
        signer.initSign(pair.getPrivate());
        signer.update(tbs);
        byte[] sig = signer.sign();

        byte[] bitString = new byte[sig.length + 1];
        bitString[0] = 0; // 0 unused bits
        System.arraycopy(sig, 0, bitString, 1, sig.length);
        byte[] cert = derSequence(concat(tbs, sigAlg, derTlv(0x03, bitString)));
        CertificateFactory.getInstance("X.509").generateCertificate(new ByteArrayInputStream(cert));
        return cert;
    }

    static final class AlignedZipWriter implements Closeable {
        private static final class CentralRecord {
            final byte[] nameBytes;
            final int method;
            final long crc;
            final long compressedSize;
            final long uncompressedSize;
            final long lfhOffset;
            final int externalAttr;

            CentralRecord(byte[] nameBytes, int method, long crc, long compressedSize,
                    long uncompressedSize, long lfhOffset, int externalAttr) {
                this.nameBytes = nameBytes;
                this.method = method;
                this.crc = crc;
                this.compressedSize = compressedSize;
                this.uncompressedSize = uncompressedSize;
                this.lfhOffset = lfhOffset;
                this.externalAttr = externalAttr;
            }
        }

        private final CountingOutput out;
        private final List<CentralRecord> records = new ArrayList<>();
        private final byte[] buffer = new byte[65536];
        private boolean closed;

        AlignedZipWriter(File file) throws IOException {
            this.out = new CountingOutput(new BufferedOutputStream(new FileOutputStream(file), 65536));
        }

        void addStoredFromZip(ZipFile zip, ZipEntry entry, int alignment) throws IOException {
            byte[] nameBytes = entry.getName().getBytes(StandardCharsets.UTF_8);
            long size = entry.getSize();
            long crc = entry.getCrc();
            if (size < 0 || crc < 0) {
                throw new IOException("Missing ZIP metadata for stored entry: " + entry.getName());
            }
            long offset = writeLfh(nameBytes, 0, crc, size, size, alignment);
            try (InputStream in = zip.getInputStream(entry)) {
                long copied = copyStream(in, out);
                if (copied != size) {
                    throw new IOException("Short read on ZIP entry: " + entry.getName());
                }
            }
            records.add(new CentralRecord(nameBytes, 0, crc, size, size, offset, 0));
        }

        void addDeflatedFromZip(ZipFile zip, ZipEntry entry) throws IOException {
            if (entry.getMethod() == ZipEntry.DEFLATED && entry.getSize() >= 0 && entry.getCompressedSize() >= 0
                    && entry.getCrc() >= 0) {
                // Re-deflate cleanly from uncompressed stream so raw stream is 100% consistent
                byte[] raw = readStream(zip.getInputStream(entry));
                addDeflatedBytes(entry.getName(), raw);
            } else {
                byte[] raw = readStream(zip.getInputStream(entry));
                addDeflatedBytes(entry.getName(), raw);
            }
        }

        void addStoredFile(String name, File file, int alignment) throws IOException {
            long crc = fileCrc32(file);
            long size = file.length();
            byte[] nameBytes = name.getBytes(StandardCharsets.UTF_8);
            long offset = writeLfh(nameBytes, 0, crc, size, size, alignment);
            try (InputStream in = new BufferedInputStream(new FileInputStream(file), 65536)) {
                long copied = copyStream(in, out);
                if (copied != size) {
                    throw new IOException("Short read copying file into APK: " + name);
                }
            }
            records.add(new CentralRecord(nameBytes, 0, crc, size, size, offset, 0));
        }

        void addStoredBytes(String name, byte[] data, int alignment) throws IOException {
            CRC32 crc32 = new CRC32();
            crc32.update(data);
            long crc = crc32.getValue();
            byte[] nameBytes = name.getBytes(StandardCharsets.UTF_8);
            long offset = writeLfh(nameBytes, 0, crc, data.length, data.length, alignment);
            out.write(data, 0, data.length);
            records.add(new CentralRecord(nameBytes, 0, crc, data.length, data.length, offset, 0));
        }

        void addDeflatedBytes(String name, byte[] data) throws IOException {
            CRC32 crc32 = new CRC32();
            crc32.update(data);
            long crc = crc32.getValue();
            byte[] compressed = deflateRaw(data);
            byte[] nameBytes = name.getBytes(StandardCharsets.UTF_8);
            long offset = writeLfh(nameBytes, 8, crc, compressed.length, data.length, 1);
            out.write(compressed, 0, compressed.length);
            records.add(new CentralRecord(nameBytes, 8, crc, compressed.length, data.length, offset, 0));
        }

        ZipLayout finish() throws IOException {
            if (closed) {
                throw new IllegalStateException("Writer already finished.");
            }
            long cdOffset = out.count;
            for (CentralRecord rec : records) {
                writeCentralHeader(rec);
            }
            long eocdOffset = out.count;
            writeEocd(records.size(), eocdOffset - cdOffset, cdOffset);
            out.flush();
            out.close();
            closed = true;
            return new ZipLayout(cdOffset, eocdOffset, out.count);
        }

        @Override
        public void close() throws IOException {
            if (!closed) {
                closed = true;
                out.close();
            }
        }

        private long writeLfh(byte[] nameBytes, int method, long crc, long compSize, long uncompSize, int alignment)
                throws IOException {
            long offset = out.count;
            int extraLen = 0;
            if (method == 0 && alignment > 1) {
                long dataPos = offset + 30L + nameBytes.length;
                int rem = (int) (dataPos % alignment);
                if (rem != 0) {
                    extraLen = alignment - rem;
                }
            }
            ByteArrayOutputStream hdr = new ByteArrayOutputStream(30 + nameBytes.length + extraLen);
            writeLe32(hdr, 0x04034b50);
            writeLe16(hdr, 20);
            writeLe16(hdr, 0x0800); // UTF-8 filename flag (bit 11)
            writeLe16(hdr, method);
            writeLe16(hdr, 0);
            writeLe16(hdr, 0x0021);
            writeLe32(hdr, crc);
            writeLe32(hdr, compSize);
            writeLe32(hdr, uncompSize);
            writeLe16(hdr, nameBytes.length);
            writeLe16(hdr, extraLen);
            hdr.write(nameBytes);
            for (int i = 0; i < extraLen; i++) {
                hdr.write(0);
            }
            byte[] bytes = hdr.toByteArray();
            out.write(bytes, 0, bytes.length);
            return offset;
        }

        private void writeCentralHeader(CentralRecord rec) throws IOException {
            ByteArrayOutputStream cd = new ByteArrayOutputStream(46 + rec.nameBytes.length);
            writeLe32(cd, 0x02014b50);
            writeLe16(cd, 20);
            writeLe16(cd, 20);
            writeLe16(cd, 0x0800);
            writeLe16(cd, rec.method);
            writeLe16(cd, 0);
            writeLe16(cd, 0x0021);
            writeLe32(cd, rec.crc);
            writeLe32(cd, rec.compressedSize);
            writeLe32(cd, rec.uncompressedSize);
            writeLe16(cd, rec.nameBytes.length);
            writeLe16(cd, 0);
            writeLe16(cd, 0);
            writeLe16(cd, 0);
            writeLe16(cd, 0);
            writeLe32(cd, rec.externalAttr);
            writeLe32(cd, rec.lfhOffset);
            cd.write(rec.nameBytes);
            byte[] bytes = cd.toByteArray();
            out.write(bytes, 0, bytes.length);
        }

        private void writeEocd(int entryCount, long cdSize, long cdOffset) throws IOException {
            ByteArrayOutputStream eocd = new ByteArrayOutputStream(22);
            writeLe32(eocd, 0x06054b50);
            writeLe16(eocd, 0);
            writeLe16(eocd, 0);
            writeLe16(eocd, entryCount);
            writeLe16(eocd, entryCount);
            writeLe32(eocd, cdSize);
            writeLe32(eocd, cdOffset);
            writeLe16(eocd, 0);
            byte[] bytes = eocd.toByteArray();
            out.write(bytes, 0, bytes.length);
        }

        private long copyStream(InputStream in, OutputStream dst) throws IOException {
            long total = 0;
            int read;
            while ((read = in.read(buffer)) != -1) {
                dst.write(buffer, 0, read);
                total += read;
            }
            return total;
        }
    }

    static void signV2(File unsignedApk, ZipLayout layout, File signedApk, SigningIdentity identity)
            throws GeneralSecurityException, IOException {
        byte[] contentDigest = computeV2Digest(unsignedApk, layout);

        byte[] digests = lengthPrefixed(concat(
                uint32Le(SIG_ECDSA_SHA256),
                lengthPrefixed(contentDigest)));
        byte[] certs = lengthPrefixed(identity.certDer);
        byte[] signedData = concat(
                lengthPrefixed(digests),
                lengthPrefixed(certs),
                uint32Le(0));

        Signature sig = Signature.getInstance("SHA256withECDSA");
        sig.initSign(identity.privateKey);
        sig.update(signedData);
        byte[] signatureBytes = sig.sign();

        byte[] signatures = lengthPrefixed(concat(
                uint32Le(SIG_ECDSA_SHA256),
                lengthPrefixed(signatureBytes)));
        byte[] signer = concat(
                lengthPrefixed(signedData),
                lengthPrefixed(signatures),
                lengthPrefixed(identity.publicKeySpkiDer));
        byte[] v2Block = lengthPrefixed(lengthPrefixed(signer));

        long pairLen = 4L + v2Block.length;
        long sizeOfBlock = 8L + pairLen + 8L + APK_SIG_BLOCK_MAGIC.length;
        ByteArrayOutputStream blockOut = new ByteArrayOutputStream((int) (8L + sizeOfBlock));
        writeLe64(blockOut, sizeOfBlock);
        writeLe64(blockOut, pairLen);
        writeLe32(blockOut, APK_SIGNATURE_SCHEME_V2_BLOCK_ID);
        blockOut.write(v2Block);
        writeLe64(blockOut, sizeOfBlock);
        blockOut.write(APK_SIG_BLOCK_MAGIC);
        byte[] signingBlock = blockOut.toByteArray();

        long eocdLen = layout.totalLength - layout.eocdOffset;
        byte[] eocd;
        try (FileInputStream in = new FileInputStream(unsignedApk)) {
            skipFully(in, layout.eocdOffset);
            eocd = readNBytes(in, (int) eocdLen);
        }
        if (eocd.length < 22 || u32(eocd, 0) != 0x06054b50) {
            throw new IOException("Invalid EOCD in unsigned APK.");
        }
        putLe32(eocd, 16, layout.cdOffset + signingBlock.length);

        try (FileInputStream in = new FileInputStream(unsignedApk);
                BufferedOutputStream out = new BufferedOutputStream(new FileOutputStream(signedApk), 65536)) {
            copyExact(in, out, layout.cdOffset);
            out.write(signingBlock);
            copyExact(in, out, layout.eocdOffset - layout.cdOffset);
            out.write(eocd);
        }
    }

    private static byte[] computeV2Digest(File apk, ZipLayout layout) throws GeneralSecurityException, IOException {
        long s1 = layout.cdOffset;
        long s3 = layout.eocdOffset - layout.cdOffset;
        long s4 = layout.totalLength - layout.eocdOffset;
        long totalChunks = chunkCount(s1) + chunkCount(s3) + chunkCount(s4);
        if (totalChunks > Integer.MAX_VALUE) {
            throw new IOException("APK too large for V2 signing.");
        }

        ByteArrayOutputStream topInput = new ByteArrayOutputStream(5 + (int) totalChunks * 32);
        topInput.write(0x5a);
        writeLe32(topInput, totalChunks);

        byte[] buf = new byte[CHUNK_SIZE];
        try (FileInputStream in = new FileInputStream(apk)) {
            hashSection(in, s1, buf, topInput);
            hashSection(in, s3, buf, topInput);
            hashSection(in, s4, buf, topInput);
        }
        return MessageDigest.getInstance("SHA-256").digest(topInput.toByteArray());
    }

    private static void hashSection(InputStream in, long length, byte[] buf, ByteArrayOutputStream topOut)
            throws GeneralSecurityException, IOException {
        long remaining = length;
        byte[] prefix = new byte[5];
        prefix[0] = (byte) 0xa5;
        while (remaining > 0) {
            int want = (int) Math.min(CHUNK_SIZE, remaining);
            int got = 0;
            while (got < want) {
                int r = in.read(buf, got, want - got);
                if (r == -1) {
                    throw new IOException("Unexpected EOF while hashing APK section.");
                }
                got += r;
            }
            putLe32(prefix, 1, got);
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            md.update(prefix);
            md.update(buf, 0, got);
            topOut.write(md.digest());
            remaining -= got;
        }
    }

    private static long chunkCount(long len) {
        return (len + CHUNK_SIZE - 1L) / CHUNK_SIZE;
    }

    private static byte[] deflateRaw(byte[] data) throws IOException {
        Deflater deflater = new Deflater(Deflater.BEST_COMPRESSION, true);
        deflater.setInput(data);
        deflater.finish();
        ByteArrayOutputStream out = new ByteArrayOutputStream(data.length);
        byte[] tmp = new byte[8192];
        while (!deflater.finished()) {
            int n = deflater.deflate(tmp);
            out.write(tmp, 0, n);
        }
        deflater.end();
        return out.toByteArray();
    }

    private static long fileCrc32(File file) throws IOException {
        CRC32 crc = new CRC32();
        byte[] buf = new byte[65536];
        try (InputStream in = new BufferedInputStream(new FileInputStream(file), 65536)) {
            int n;
            while ((n = in.read(buf)) != -1) {
                crc.update(buf, 0, n);
            }
        }
        return crc.getValue();
    }

    static byte[] readStream(InputStream in) throws IOException {
        try (InputStream src = in) {
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            byte[] buf = new byte[16384];
            int n;
            while ((n = src.read(buf)) != -1) {
                out.write(buf, 0, n);
            }
            return out.toByteArray();
        }
    }

    private static byte[] readAll(File file) throws IOException {
        try (FileInputStream in = new FileInputStream(file)) {
            return readStream(in);
        }
    }

    private static void restrictOwnerOnly(File file) {
        if (file == null) return;
        file.setReadable(false, false);
        file.setWritable(false, false);
        file.setReadable(true, true);
        file.setWritable(true, true);
        if (file.isDirectory()) {
            file.setExecutable(false, false);
            file.setExecutable(true, true);
        }
    }

    private static void writeBytesAtomic(File file, byte[] data, boolean ownerOnly) throws IOException {
        File parent = file.getParentFile();
        if (parent != null && !parent.isDirectory() && !parent.mkdirs()) {
            throw new IOException("Could not create parent directory for " + file.getName());
        }
        File tmp = File.createTempFile("." + file.getName() + ".", ".tmp", parent);
        boolean moved = false;
        try {
            if (ownerOnly) {
                restrictOwnerOnly(tmp);
            }
            try (FileOutputStream out = new FileOutputStream(tmp)) {
                out.write(data);
                out.getFD().sync();
            }
            if (ownerOnly) {
                restrictOwnerOnly(tmp);
            }
            if (tmp.renameTo(file)) {
                moved = true;
            } else {
                // Windows cannot renameTo over an existing destination.
                if (file.exists() && !file.delete()) {
                    throw new IOException("Could not replace existing file: " + file.getName());
                }
                if (!tmp.renameTo(file)) {
                    throw new IOException("Could not move temporary file into place: " + file.getName());
                }
                moved = true;
            }
            if (ownerOnly) {
                restrictOwnerOnly(file);
            }
        } finally {
            if (!moved) {
                tmp.delete();
            }
        }
    }

    private static void skipFully(InputStream in, long n) throws IOException {
        long rem = n;
        byte[] sink = new byte[8192];
        while (rem > 0) {
            int r = in.read(sink, 0, (int) Math.min(sink.length, rem));
            if (r == -1) {
                throw new IOException("Unexpected EOF skipping bytes.");
            }
            rem -= r;
        }
    }

    private static byte[] readNBytes(InputStream in, int len) throws IOException {
        byte[] out = new byte[len];
        int got = 0;
        while (got < len) {
            int r = in.read(out, got, len - got);
            if (r == -1) {
                throw new IOException("Unexpected EOF reading bytes.");
            }
            got += r;
        }
        return out;
    }

    private static void copyExact(InputStream in, OutputStream out, long len) throws IOException {
        byte[] buf = new byte[65536];
        long rem = len;
        while (rem > 0) {
            int r = in.read(buf, 0, (int) Math.min(buf.length, rem));
            if (r == -1) {
                throw new IOException("Unexpected EOF copying APK bytes.");
            }
            out.write(buf, 0, r);
            rem -= r;
        }
    }

    private static byte[] lengthPrefixed(byte[] payload) {
        byte[] out = new byte[4 + payload.length];
        putLe32(out, 0, payload.length);
        System.arraycopy(payload, 0, out, 4, payload.length);
        return out;
    }

    private static byte[] uint32Le(long v) {
        byte[] out = new byte[4];
        putLe32(out, 0, v);
        return out;
    }

    private static byte[] concat(byte[]... parts) throws IOException {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        for (byte[] part : parts) {
            out.write(part);
        }
        return out.toByteArray();
    }

    private static byte[] derSequence(byte[] body) throws IOException {
        return derTlv(0x30, body);
    }

    private static byte[] derTlv(int tag, byte[] content) throws IOException {
        ByteArrayOutputStream out = new ByteArrayOutputStream(content.length + 6);
        out.write(tag);
        int len = content.length;
        if (len < 0x80) {
            out.write(len);
        } else if (len <= 0xFF) {
            out.write(0x81);
            out.write(len);
        } else if (len <= 0xFFFF) {
            out.write(0x82);
            out.write((len >>> 8) & 0xFF);
            out.write(len & 0xFF);
        } else {
            out.write(0x83);
            out.write((len >>> 16) & 0xFF);
            out.write((len >>> 8) & 0xFF);
            out.write(len & 0xFF);
        }
        out.write(content);
        return out.toByteArray();
    }

    private static int u32(byte[] b, int off) {
        return (b[off] & 0xFF)
                | ((b[off + 1] & 0xFF) << 8)
                | ((b[off + 2] & 0xFF) << 16)
                | ((b[off + 3] & 0xFF) << 24);
    }

    private static void putLe32(byte[] b, int off, long v) {
        b[off] = (byte) (v & 0xFF);
        b[off + 1] = (byte) ((v >>> 8) & 0xFF);
        b[off + 2] = (byte) ((v >>> 16) & 0xFF);
        b[off + 3] = (byte) ((v >>> 24) & 0xFF);
    }

    private static void writeLe16(OutputStream out, int v) throws IOException {
        out.write(v & 0xFF);
        out.write((v >>> 8) & 0xFF);
    }

    private static void writeLe32(OutputStream out, long v) throws IOException {
        out.write((int) (v & 0xFF));
        out.write((int) ((v >>> 8) & 0xFF));
        out.write((int) ((v >>> 16) & 0xFF));
        out.write((int) ((v >>> 24) & 0xFF));
    }

    private static void writeLe64(OutputStream out, long v) throws IOException {
        writeLe32(out, v);
        writeLe32(out, v >>> 32);
    }

    private static final class CountingOutput extends OutputStream {
        private final OutputStream delegate;
        long count;

        CountingOutput(OutputStream delegate) {
            this.delegate = delegate;
        }

        @Override
        public void write(int b) throws IOException {
            delegate.write(b);
            count++;
        }

        @Override
        public void write(byte[] b, int off, int len) throws IOException {
            delegate.write(b, off, len);
            count += len;
        }

        @Override
        public void flush() throws IOException {
            delegate.flush();
        }

        @Override
        public void close() throws IOException {
            delegate.close();
        }
    }
}
