package dev.aether.mobile;

import android.content.Context;
import android.os.Build;
import android.util.AtomicFile;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileNotFoundException;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Enumeration;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.UUID;
import java.util.zip.ZipEntry;
import java.util.zip.ZipFile;
import java.util.zip.ZipOutputStream;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

final class ProjectStore {
    private static final Object INSTALL_LOCK = new Object();
    private static final Set<File> ACTIVE_DOWNLOADS = new HashSet<>();
    static final String DEMO_ASSET = "demo/house_price.aether";
    private static final int MANIFEST_LIMIT = 1024 * 1024;
    private final Context context;
    private final File root;
    private final AtomicFile index;
    private final Map<String, String> namesByFolder = new HashMap<>();

    static final class Entry {
        final String id, name;
        Entry(String id, String name) {
            this.id = id;
            this.name = name;
        }
    }

    static final class ImportResult {
        final Project project;
        final boolean reusedVersion;
        final String previousFolder;

        ImportResult(Project project, boolean reusedVersion, String previousFolder) {
            this.project = project;
            this.reusedVersion = reusedVersion;
            this.previousFolder = previousFolder;
        }
    }

    ProjectStore(Context context) throws IOException {
        this.context = context.getApplicationContext();
        root = new File(context.getFilesDir(), "projects");
        if (!root.isDirectory() && !root.mkdirs()) {
            throw new IOException("Could not create local project storage.");
        }
        index = new AtomicFile(new File(root, "index.json"));
        synchronized (INSTALL_LOCK) {
            JSONObject library = readIndex();
            pruneLegacyProjects(library);
            Set<String> saved = installedFolders(library);
            File[] entries = root.listFiles();
            if (entries != null) {
                for (File entry : entries) {
                    String name = entry.getName();
                    if (entry.isFile() && name.startsWith("download-") && name.endsWith(".aether")
                            && !ACTIVE_DOWNLOADS.contains(entry)) {
                        entry.delete();
                    } else if (entry.isDirectory() && versionFolder(name) && !saved.contains(name)) {
                        removeVersion(entry);
                    }
                }
            }
        }
    }

    private void pruneLegacyProjects(JSONObject library) throws IOException {
        try {
            JSONObject projects = library.getJSONObject("projects");
            List<String> toRemove = new ArrayList<>();
            for (Iterator<String> ids = projects.keys(); ids.hasNext();) {
                String id = ids.next();
                String folder = projects.getString(id);
                try {
                    readProject(folder);
                } catch (IOException | JSONException incompatible) {
                    toRemove.add(id);
                }
            }
            if (!toRemove.isEmpty()) {
                String active = library.optString("active");
                for (String id : toRemove) {
                    projects.remove(id);
                    if (id.equals(active)) {
                        active = "";
                    }
                }
                if (active.isEmpty() && projects.length() > 0) {
                    active = projects.keys().next();
                }
                library.put("active", active);
                writeIndex(library);
            }
        } catch (JSONException error) {
            throw new IOException("The saved projects could not be inspected.", error);
        }
    }

    private JSONObject readIndex() throws IOException {
        try {
            return new JSONObject(new String(index.readFully(), StandardCharsets.UTF_8));
        } catch (FileNotFoundException missing) {
            JSONObject empty = new JSONObject();
            try {
                empty.put("projects", new JSONObject()).put("active", "");
            } catch (JSONException impossible) {
                throw new IllegalStateException(impossible);
            }
            writeIndex(empty);
            return empty;
        } catch (JSONException error) {
            throw new IOException("The saved projects could not be opened.", error);
        }
    }

    private void writeIndex(JSONObject library) throws IOException {
        String data = library.toString();
        FileOutputStream pointer = index.startWrite();
        try {
            pointer.write(data.getBytes(StandardCharsets.UTF_8));
            index.finishWrite(pointer);
        } catch (IOException error) {
            index.failWrite(pointer);
            throw error;
        }
        if (!data.equals(new String(index.readFully(), StandardCharsets.UTF_8))) {
            throw new IOException("Could not save the project library.");
        }
    }

    private static Set<String> installedFolders(JSONObject library) throws IOException {
        try {
            JSONObject projects = library.getJSONObject("projects");
            Set<String> saved = new HashSet<>();
            for (Iterator<String> ids = projects.keys(); ids.hasNext();) {
                String id = ids.next();
                String folder = projects.getString(id);
                if (id.length() > 80 || !id.matches("[a-z0-9]+(?:[-_][a-z0-9]+)*")
                        || !versionFolder(folder) || !saved.add(folder)) {
                    throw new IOException("The saved project library is invalid.");
                }
            }
            String selected = library.getString("active");
            if (!selected.isEmpty() && !projects.has(selected)) {
                throw new IOException("The saved project selection is invalid.");
            }
            return saved;
        } catch (JSONException error) {
            throw new IOException("The saved project library is invalid.", error);
        }
    }

    private static boolean versionFolder(String name) {
        return name.matches("[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}");
    }

    Project current() throws IOException, JSONException {
        synchronized (INSTALL_LOCK) {
            JSONObject library = readIndex();
            String id = library.getString("active");
            return id.isEmpty() ? null : readProject(library.getJSONObject("projects").getString(id));
        }
    }

    List<Entry> projects() throws IOException, JSONException {
        List<Entry> result = new ArrayList<>();
        synchronized (INSTALL_LOCK) {
            JSONObject library = readIndex();
            namesByFolder.keySet().retainAll(installedFolders(library));
            JSONObject projects = library.getJSONObject("projects");
            for (Iterator<String> ids = projects.keys(); ids.hasNext();) {
                String id = ids.next();
                String folder = projects.getString(id);
                String name = namesByFolder.get(folder);
                if (name == null) {
                    name = readProject(folder).name;
                    namesByFolder.put(folder, name);
                }
                result.add(new Entry(id, name));
            }
        }
        result.sort((a, b) -> a.name.compareToIgnoreCase(b.name));
        return result;
    }

    Project select(String id) throws IOException, JSONException {
        synchronized (INSTALL_LOCK) {
            JSONObject library = readIndex();
            Project project = readProject(library.getJSONObject("projects").getString(id));
            library.put("active", id);
            writeIndex(library);
            return project;
        }
    }

    Project delete(String id) throws IOException, JSONException {
        synchronized (INSTALL_LOCK) {
            JSONObject library = readIndex();
            JSONObject projects = library.getJSONObject("projects");
            String folder = projects.getString(id);
            projects.remove(id);
            String selected = library.getString("active");
            if (id.equals(selected)) {
                Iterator<String> ids = projects.keys();
                selected = ids.hasNext() ? ids.next() : "";
                library.put("active", selected);
            }
            Project next = selected.isEmpty() ? null : readProject(projects.getString(selected));
            writeIndex(library);
            removeVersion(new File(root, folder));
            return next;
        }
    }

    private Project readProject(String folder) throws IOException, JSONException {
        if (!versionFolder(folder)) {
            throw new IOException("The saved project pointer is invalid.");
        }
        File directory = new File(root, folder);
        try (InputStream stream = new FileInputStream(new File(directory, "manifest.json"))) {
            String text = readText(stream);
            Map<String, Object> parsedManifest = StrictJson.parseObject(text);
            JSONObject manifest = new JSONObject(text);
            return new Project(directory, text, manifest, parsedManifest, RuntimeAdapter.fromSavedManifest(manifest));
        } catch (IllegalArgumentException error) {
            throw new IOException("The saved project manifest is invalid.", error);
        }
    }

    ImportResult importFromStream(InputStream source) throws Exception {
        File bundle;
        synchronized (INSTALL_LOCK) {
            bundle = File.createTempFile("download-", ".aether", root);
            ACTIVE_DOWNLOADS.add(bundle);
        }
        try {
            MessageDigest digest = Pairing.sha256();
            try (FileOutputStream dst = new FileOutputStream(bundle)) {
                Pairing.copy(source, dst, digest, Pairing.BUNDLE_LIMIT);
                dst.getFD().sync();
            }
            synchronized (INSTALL_LOCK) {
                return install(bundle, null);
            }
        } finally {
            synchronized (INSTALL_LOCK) {
                ACTIVE_DOWNLOADS.remove(bundle);
                bundle.delete();
            }
        }
    }

    ImportResult importFromAsset(String assetPath) throws Exception {
        try (InputStream source = context.getAssets().open(assetPath)) {
            return importFromStream(source);
        }
    }

    ImportResult importFrom(Pairing pairing) throws Exception {
        File bundle;
        synchronized (INSTALL_LOCK) {
            bundle = File.createTempFile("download-", ".aether", root);
            ACTIVE_DOWNLOADS.add(bundle);
        }
        try {
            pairing.download(bundle);
            synchronized (INSTALL_LOCK) {
                return install(bundle, pairing);
            }
        } finally {
            synchronized (INSTALL_LOCK) {
                ACTIVE_DOWNLOADS.remove(bundle);
                bundle.delete();
            }
        }
    }

    Project installBundled(StandaloneConfig config) throws Exception {
        File marker = new File(root, "standalone-installed.sha256");
        if (config.bundleSha256 != null && !config.bundleSha256.isEmpty() && marker.isFile()) {
            try (FileInputStream in = new FileInputStream(marker)) {
                String savedSha = readText(in).trim();
                Project existing = current();
                if (config.bundleSha256.equals(savedSha) && existing != null) {
                    return existing;
                }
            } catch (IOException | JSONException ignored) {
                // Reinstall bundled archive if marker or active project is unreadable
            }
        }
        File bundle;
        synchronized (INSTALL_LOCK) {
            bundle = File.createTempFile("download-", ".aether", root);
            ACTIVE_DOWNLOADS.add(bundle);
        }
        try {
            MessageDigest digest = Pairing.sha256();
            try (InputStream src = context.getAssets().open(config.bundleAsset);
                    FileOutputStream dst = new FileOutputStream(bundle)) {
                Pairing.copy(src, dst, digest, Pairing.BUNDLE_LIMIT);
                dst.getFD().sync();
            }
            String actualSha = Pairing.hex(digest.digest());
            if (config.bundleSha256 != null && !config.bundleSha256.isEmpty()
                    && !config.bundleSha256.equals(actualSha)) {
                throw new IOException("The bundled standalone project failed its checksum verification.");
            }
            ImportResult imported;
            synchronized (INSTALL_LOCK) {
                imported = install(bundle, null);
                try (FileOutputStream out = new FileOutputStream(marker)) {
                    out.write(actualSha.getBytes(StandardCharsets.UTF_8));
                    out.getFD().sync();
                }
            }
            return imported.project;
        } finally {
            synchronized (INSTALL_LOCK) {
                ACTIVE_DOWNLOADS.remove(bundle);
                bundle.delete();
            }
        }
    }

    void writeProjectArchive(Project project, OutputStream out) throws IOException, JSONException {
        JSONObject manifest = new JSONObject(project.manifestText);
        JSONArray inventory = manifest.getJSONArray("files");
        try (ZipOutputStream zip = new ZipOutputStream(out)) {
            zip.putNextEntry(new ZipEntry("manifest.json"));
            zip.write(project.manifestText.getBytes(StandardCharsets.UTF_8));
            zip.closeEntry();
            byte[] buf = new byte[65536];
            for (int i = 0; i < inventory.length(); i++) {
                JSONObject record = inventory.getJSONObject(i);
                String path = record.getString("path");
                String expectedSha = record.getString("sha256");
                long expectedSize = record.getLong("bytes");
                File srcFile = project.assetFile(path);
                if (!srcFile.isFile()) {
                    throw new IOException("Missing installed project asset: " + path);
                }
                ZipEntry entry = new ZipEntry(path);
                zip.putNextEntry(entry);
                MessageDigest digest = Pairing.sha256();
                long total = 0;
                try (FileInputStream in = new FileInputStream(srcFile)) {
                    int n;
                    while ((n = in.read(buf)) != -1) {
                        digest.update(buf, 0, n);
                        zip.write(buf, 0, n);
                        total += n;
                    }
                }
                if (total != expectedSize || !expectedSha.equals(Pairing.hex(digest.digest()))) {
                    throw new IOException("Installed project asset failed checksum verification: " + path);
                }
                zip.closeEntry();
            }
            zip.finish();
        }
    }

    private ImportResult install(File bundle, Pairing pairing) throws Exception {
        JSONObject library = readIndex();
        JSONObject projects = library.getJSONObject("projects");
        File candidate = new File(root, UUID.randomUUID().toString());
        if (!candidate.mkdir()) {
            throw new IOException("Could not prepare a place for the download.");
        }
        ImportResult imported = ProjectActivation.activate(() -> prepareVersion(bundle, candidate, pairing), project -> {
            String previous = projects.optString(project.id);
            boolean replacedVersion = reusedVersion(project, previous);
            projects.put(project.id, candidate.getName());
            library.put("active", project.id);
            writeIndex(library);
            return new ImportResult(project, replacedVersion, previous);
        }, () -> removeVersion(candidate));
        if (versionFolder(imported.previousFolder)) {
            removeVersion(new File(root, imported.previousFolder));
        }
        return imported;
    }

    private boolean reusedVersion(Project candidate, String previous) throws Exception {
        if (!versionFolder(previous)) {
            return false;
        }
        Project existing;
        try {
            existing = readProject(previous);
        } catch (FileNotFoundException | JSONException unreadable) {
            return false;
        }
        return candidate.version.equals(existing.version)
                && !candidate.contentFingerprint().equals(existing.contentFingerprint());
    }

    private Project prepareVersion(File bundle, File candidate, Pairing pairing) throws Exception {
        try (ZipFile archive = new ZipFile(bundle)) {
            ZipEntry entry = archive.getEntry("manifest.json");
            if (entry == null) {
                throw new IOException("The bundle is missing its manifest.");
            }
            String manifestText;
            try (InputStream input = archive.getInputStream(entry)) {
                manifestText = readText(input);
            }
            RuntimeAdapter adapter = checkCompatibility(manifestText);
            Map<String, Object> parsedManifest = StrictJson.parseObject(manifestText);
            JSONObject manifest = new JSONObject(manifestText);
            Project project = new Project(candidate, manifestText, manifest, parsedManifest, adapter);
            if (pairing != null) {
                if (!project.name.equals(pairing.projectName) || !project.version.equals(pairing.projectVersion)) {
                    throw new IOException("The project name or version differs from the QR code.");
                }
                if (pairing.requiredRuntime != null && !pairing.requiredRuntime.equals(
                        project.adapter.id + "@" + project.runtimeVersion())) {
                    throw new IOException("The project's runtime differs from the QR code. Generate a fresh project QR.");
                }
            }
            extractAssets(archive, manifest.getJSONArray("files"), project);
            try (PipelineRunner runner = PipelineRunner.create(context, project)) {
                runner.verifyExamples();
            }
            project.contentFingerprint();
            try (FileOutputStream output = new FileOutputStream(new File(candidate, "manifest.json"))) {
                output.write(manifestText.getBytes(StandardCharsets.UTF_8));
                output.getFD().sync();
            }
            return project;
        }
    }

    private RuntimeAdapter checkCompatibility(String manifestText) throws IOException {
        String contract = readAsset("android_compatibility.json");
        String runtimeId = CompatibilityChecker.check(
                manifestText, contract, Build.VERSION.SDK_INT, Arrays.asList(Build.SUPPORTED_ABIS));
        return RuntimeAdapter.fromId(runtimeId);
    }

    private String readAsset(String path) throws IOException {
        return readAsset(context, path);
    }

    static String readAsset(Context context, String path) throws IOException {
        try (InputStream input = context.getAssets().open(path)) {
            return readText(input);
        }
    }

    private static void extractAssets(ZipFile archive, JSONArray inventory, Project project)
            throws IOException, JSONException {
        Set<String> expectedEntries = new HashSet<>();
        expectedEntries.add("manifest.json");
        Set<String> remaining = new HashSet<>();
        for (int i = 0; i < inventory.length(); i++) {
            String path = inventory.getJSONObject(i).getString("path");
            expectedEntries.add(path);
            remaining.add(path);
        }
        for (Enumeration<? extends ZipEntry> iterator = archive.entries(); iterator.hasMoreElements();) {
            if (!expectedEntries.remove(iterator.nextElement().getName())) {
                throw new IOException("The bundle contains an unexpected or duplicate file.");
            }
        }
        if (!expectedEntries.isEmpty()) {
            throw new IOException("A required file is missing from the bundle.");
        }
        long total = 0;
        for (int i = 0; i < inventory.length(); i++) {
            JSONObject record = inventory.getJSONObject(i);
            String name = record.getString("path");
            String hash = record.getString("sha256");
            long size = record.getLong("bytes");
            ZipEntry entry = archive.getEntry(name);
            if (!remaining.remove(name) || !name.startsWith("assets/") || size < 1 || size > Pairing.BUNDLE_LIMIT
                    || entry.getSize() != size || !Pairing.hexDigest(hash)) {
                throw new IOException("A bundle file has invalid size, path, or checksum metadata.");
            }
            total += size;
            if (total > Pairing.BUNDLE_LIMIT) {
                throw new IOException("The bundle exceeds the pilot storage limit.");
            }
            File destination = project.assetFile(name);
            MessageDigest digest = Pairing.sha256();
            try (InputStream input = archive.getInputStream(entry);
                    FileOutputStream output = new FileOutputStream(destination)) {
                if (Pairing.copy(input, output, digest, size) != size
                        || !hash.equals(Pairing.hex(digest.digest()))) {
                    throw new IOException("A bundle file failed its checksum check.");
                }
                output.getFD().sync();
            }
            if (name.toLowerCase().endsWith(".tflite")) {
                byte[] header = new byte[8];
                try (FileInputStream check = new FileInputStream(destination)) {
                    if (check.read(header) != 8 || header[4] != 'T' || header[5] != 'F'
                            || header[6] != 'L' || header[7] != '3') {
                        throw new IOException("The model file is missing its LiteRT flatbuffer identifier.");
                    }
                }
            }
        }
        if (!remaining.isEmpty()) {
            throw new IOException("The file inventory is incomplete.");
        }
    }

    private static String readText(InputStream input) throws IOException {
        ByteArrayOutputStream output = new ByteArrayOutputStream();
        byte[] bytes = new byte[8192];
        int count;
        while ((count = input.read(bytes)) != -1) {
            if (output.size() + count > MANIFEST_LIMIT) {
                throw new IOException("The bundle manifest is too large.");
            }
            output.write(bytes, 0, count);
        }
        return StandardCharsets.UTF_8.newDecoder().decode(java.nio.ByteBuffer.wrap(output.toByteArray())).toString();
    }

    private static void removeVersion(File folder) {
        File[] files = folder.listFiles();
        if (files != null) {
            for (File file : files) {
                file.delete();
            }
        }
        folder.delete();
    }
}
