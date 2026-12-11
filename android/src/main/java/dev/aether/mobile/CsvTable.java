package dev.aether.mobile;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/** Pure-Java RFC 4180 CSV parser with strict UTF-8, BOM stripping, byte limits, and row limits. */
final class CsvTable {
    static final long DEFAULT_MAX_BYTES = 16L * 1024L * 1024L;
    static final int DEFAULT_MAX_ROWS = 50_000;

    static final class Row {
        final int rowNumber;
        final String[] cells;
        private final Map<String, Integer> headerIndex;

        Row(int rowNumber, String[] cells, Map<String, Integer> headerIndex) {
            this.rowNumber = rowNumber;
            this.cells = cells;
            this.headerIndex = headerIndex;
        }

        String cell(String column) {
            Integer idx = headerIndex.get(column);
            if (idx == null || idx < 0 || idx >= cells.length) {
                return "";
            }
            return cells[idx];
        }
    }

    final List<String> headers;
    final Map<String, Integer> headerIndex;
    private final Map<String, String> lowerToHeader;
    final List<Row> rows;

    private CsvTable(List<String> headers, Map<String, Integer> headerIndex,
            Map<String, String> lowerToHeader, List<Row> rows) {
        this.headers = Collections.unmodifiableList(headers);
        this.headerIndex = Collections.unmodifiableMap(headerIndex);
        this.lowerToHeader = Collections.unmodifiableMap(lowerToHeader);
        this.rows = Collections.unmodifiableList(rows);
    }

    String resolveHeader(String name) {
        if (name == null) return null;
        if (headerIndex.containsKey(name)) return name;
        return lowerToHeader.get(name.toLowerCase(Locale.ROOT));
    }

    static CsvTable parse(InputStream in, long maxBytes, int maxRows) throws IOException {
        if (in == null) {
            throw new IOException("Could not open CSV input stream.");
        }
        ByteArrayOutputStream buffer = new ByteArrayOutputStream();
        byte[] chunk = new byte[8192];
        long total = 0;
        int read;
        while ((read = in.read(chunk)) != -1) {
            total += read;
            if (total > maxBytes) {
                throw new IOException("Evaluation CSV exceeds the " + (maxBytes / (1024L * 1024L)) + " MB size limit.");
            }
            buffer.write(chunk, 0, read);
        }
        String text;
        try {
            text = StandardCharsets.UTF_8.newDecoder()
                    .onMalformedInput(CodingErrorAction.REPORT)
                    .onUnmappableCharacter(CodingErrorAction.REPORT)
                    .decode(ByteBuffer.wrap(buffer.toByteArray()))
                    .toString();
        } catch (CharacterCodingException error) {
            throw new IOException("Evaluation CSV must be valid UTF-8 text.", error);
        }
        return parse(text, maxRows);
    }

    static CsvTable parse(String rawText, int maxRows) throws IOException {
        if (rawText == null) {
            throw new IOException("Evaluation CSV is empty.");
        }
        String text = rawText;
        if (!text.isEmpty() && text.charAt(0) == '\uFEFF') {
            text = text.substring(1);
        }

        List<List<String>> parsedRecords = parseRecords(text);
        List<String> headers = null;
        Map<String, Integer> headerIndex = new LinkedHashMap<>();
        Map<String, String> lowerToHeader = new LinkedHashMap<>();
        List<Row> rows = new ArrayList<>();
        int dataRowNum = 0;

        for (List<String> record : parsedRecords) {
            if (isBlankRecord(record)) {
                continue;
            }
            if (headers == null) {
                headers = new ArrayList<>(record.size());
                for (int i = 0; i < record.size(); i++) {
                    String col = record.get(i).trim();
                    if (col.isEmpty()) {
                        throw new IOException("Evaluation CSV header cannot contain empty column names.");
                    }
                    if (headerIndex.containsKey(col)) {
                        throw new IOException("Evaluation CSV header contains duplicate column '" + col + "'.");
                    }
                    headers.add(col);
                    headerIndex.put(col, i);
                    lowerToHeader.putIfAbsent(col.toLowerCase(Locale.ROOT), col);
                }
                continue;
            }
            if (record.size() > headers.size()) {
                throw new IOException("Row " + (dataRowNum + 1) + " has " + record.size()
                        + " columns, expected " + headers.size() + ".");
            }
            dataRowNum++;
            if (dataRowNum > maxRows) {
                throw new IOException("Evaluation CSV exceeds the " + maxRows + " row limit.");
            }
            String[] cells = new String[headers.size()];
            for (int i = 0; i < headers.size(); i++) {
                cells[i] = i < record.size() ? record.get(i) : "";
            }
            rows.add(new Row(dataRowNum, cells, headerIndex));
        }

        if (headers == null) {
            throw new IOException("Evaluation CSV is empty.");
        }
        if (rows.isEmpty()) {
            throw new IOException("Evaluation CSV has headers but no data rows.");
        }
        return new CsvTable(headers, headerIndex, lowerToHeader, rows);
    }

    private static boolean isBlankRecord(List<String> record) {
        if (record.isEmpty()) {
            return true;
        }
        for (String cell : record) {
            if (!cell.isEmpty()) {
                return false;
            }
        }
        return true;
    }

    private static List<List<String>> parseRecords(String text) throws IOException {
        List<List<String>> records = new ArrayList<>();
        List<String> currentRow = new ArrayList<>();
        StringBuilder field = new StringBuilder();
        boolean inQuotes = false;
        boolean justClosedQuote = false;
        boolean atFieldStart = true;

        int len = text.length();
        for (int i = 0; i < len; i++) {
            char ch = text.charAt(i);
            if (inQuotes) {
                if (ch == '"') {
                    if (i + 1 < len && text.charAt(i + 1) == '"') {
                        field.append('"');
                        i++;
                    } else {
                        inQuotes = false;
                        justClosedQuote = true;
                    }
                } else {
                    field.append(ch);
                }
            } else if (justClosedQuote) {
                if (ch == ',') {
                    currentRow.add(field.toString());
                    field.setLength(0);
                    justClosedQuote = false;
                    atFieldStart = true;
                } else if (ch == '\r') {
                    if (i + 1 < len && text.charAt(i + 1) == '\n') {
                        i++;
                    }
                    currentRow.add(field.toString());
                    records.add(currentRow);
                    currentRow = new ArrayList<>();
                    field.setLength(0);
                    justClosedQuote = false;
                    atFieldStart = true;
                } else if (ch == '\n') {
                    currentRow.add(field.toString());
                    records.add(currentRow);
                    currentRow = new ArrayList<>();
                    field.setLength(0);
                    justClosedQuote = false;
                    atFieldStart = true;
                } else {
                    throw new IOException("Malformed CSV quote before '" + ch + "'.");
                }
            } else {
                if (atFieldStart && ch == '"') {
                    inQuotes = true;
                    atFieldStart = false;
                } else if (ch == ',') {
                    currentRow.add(field.toString());
                    field.setLength(0);
                    atFieldStart = true;
                } else if (ch == '\r') {
                    if (i + 1 < len && text.charAt(i + 1) == '\n') {
                        i++;
                    }
                    currentRow.add(field.toString());
                    records.add(currentRow);
                    currentRow = new ArrayList<>();
                    field.setLength(0);
                    atFieldStart = true;
                } else if (ch == '\n') {
                    currentRow.add(field.toString());
                    records.add(currentRow);
                    currentRow = new ArrayList<>();
                    field.setLength(0);
                    atFieldStart = true;
                } else {
                    field.append(ch);
                    atFieldStart = false;
                }
            }
        }
        if (inQuotes) {
            throw new IOException("Unclosed quoted field in CSV.");
        }
        if (field.length() > 0 || !currentRow.isEmpty() || justClosedQuote) {
            currentRow.add(field.toString());
            records.add(currentRow);
        }
        return records;
    }
}
