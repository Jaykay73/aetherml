package dev.aether.mobile;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Strict RFC 8259 JSON parser rejecting duplicate keys, non-finite numbers, and deep nesting. */
final class StrictJson {
    static final int MAX_DEPTH = 20;
    private final String text;
    private final int length;
    private int pos;

    private StrictJson(String text) {
        this.text = text;
        this.length = text.length();
    }

    static Object parse(String text) {
        if (text == null) {
            throw new IllegalArgumentException("Expected JSON text.");
        }
        StrictJson parser = new StrictJson(text);
        parser.skipWhitespace();
        Object value = parser.readValue(1);
        parser.skipWhitespace();
        if (parser.pos != parser.length) {
            throw new IllegalArgumentException("Unexpected trailing characters in JSON.");
        }
        return value;
    }

    @SuppressWarnings("unchecked")
    static Map<String, Object> parseObject(String text) {
        Object value = parse(text);
        if (!(value instanceof Map)) {
            throw new IllegalArgumentException("Expected a JSON object.");
        }
        return (Map<String, Object>) value;
    }

    private Object readValue(int depth) {
        skipWhitespace();
        if (pos >= length) {
            throw new IllegalArgumentException("Unexpected end of JSON.");
        }
        char ch = text.charAt(pos);
        switch (ch) {
            case '{': return readObject(depth);
            case '[': return readArray(depth);
            case '"': return readString();
            case 't': return readLiteral("true", Boolean.TRUE);
            case 'f': return readLiteral("false", Boolean.FALSE);
            case 'n': return readLiteral("null", null);
            default:
                if (ch == '-' || (ch >= '0' && ch <= '9')) {
                    return readNumber();
                }
                throw new IllegalArgumentException("Invalid JSON token or non-finite number.");
        }
    }

    private Map<String, Object> readObject(int depth) {
        if (depth > MAX_DEPTH) {
            throw new IllegalArgumentException("The bundle manifest is nested too deeply.");
        }
        pos++; // '{'
        Map<String, Object> map = new LinkedHashMap<>();
        skipWhitespace();
        if (pos < length && text.charAt(pos) == '}') {
            pos++;
            return map;
        }
        while (true) {
            skipWhitespace();
            if (pos >= length || text.charAt(pos) != '"') {
                throw new IllegalArgumentException("Expected object key string.");
            }
            String key = readString();
            if (map.containsKey(key)) {
                throw new IllegalArgumentException("Duplicate JSON keys are not allowed in a bundle.");
            }
            skipWhitespace();
            if (pos >= length || text.charAt(pos) != ':') {
                throw new IllegalArgumentException("Expected ':' after object key.");
            }
            pos++;
            map.put(key, readValue(depth + 1));
            skipWhitespace();
            if (pos >= length) {
                throw new IllegalArgumentException("Unterminated JSON object.");
            }
            char next = text.charAt(pos++);
            if (next == '}') {
                return map;
            }
            if (next != ',') {
                throw new IllegalArgumentException("Expected ',' or '}' in JSON object.");
            }
        }
    }

    private List<Object> readArray(int depth) {
        if (depth > MAX_DEPTH) {
            throw new IllegalArgumentException("The bundle manifest is nested too deeply.");
        }
        pos++; // '['
        List<Object> list = new ArrayList<>();
        skipWhitespace();
        if (pos < length && text.charAt(pos) == ']') {
            pos++;
            return list;
        }
        while (true) {
            list.add(readValue(depth + 1));
            skipWhitespace();
            if (pos >= length) {
                throw new IllegalArgumentException("Unterminated JSON array.");
            }
            char next = text.charAt(pos++);
            if (next == ']') {
                return list;
            }
            if (next != ',') {
                throw new IllegalArgumentException("Expected ',' or ']' in JSON array.");
            }
        }
    }

    private String readString() {
        pos++; // '"'
        StringBuilder out = new StringBuilder();
        while (pos < length) {
            char ch = text.charAt(pos++);
            if (ch == '"') {
                return out.toString();
            }
            if (ch < 0x20) {
                throw new IllegalArgumentException("Unescaped control character in JSON string.");
            }
            if (ch != '\\') {
                out.append(ch);
                continue;
            }
            if (pos >= length) {
                throw new IllegalArgumentException("Unterminated escape sequence.");
            }
            char esc = text.charAt(pos++);
            switch (esc) {
                case '"': out.append('"'); break;
                case '\\': out.append('\\'); break;
                case '/': out.append('/'); break;
                case 'b': out.append('\b'); break;
                case 'f': out.append('\f'); break;
                case 'n': out.append('\n'); break;
                case 'r': out.append('\r'); break;
                case 't': out.append('\t'); break;
                case 'u':
                    if (pos + 4 > length) {
                        throw new IllegalArgumentException("Incomplete unicode escape.");
                    }
                    int code = 0;
                    for (int i = 0; i < 4; i++) {
                        int hex = Character.digit(text.charAt(pos++), 16);
                        if (hex < 0) {
                            throw new IllegalArgumentException("Invalid unicode escape.");
                        }
                        code = (code << 4) | hex;
                    }
                    out.append((char) code);
                    break;
                default:
                    throw new IllegalArgumentException("Invalid escape character.");
            }
        }
        throw new IllegalArgumentException("Unterminated JSON string.");
    }

    private Object readLiteral(String expected, Object value) {
        if (!text.startsWith(expected, pos)) {
            throw new IllegalArgumentException("Invalid JSON literal.");
        }
        pos += expected.length();
        return value;
    }

    private Number readNumber() {
        int start = pos;
        if (text.charAt(pos) == '-') {
            pos++;
        }
        if (pos >= length) {
            throw new IllegalArgumentException("Invalid JSON number.");
        }
        if (text.charAt(pos) == '0') {
            pos++;
        } else if (text.charAt(pos) >= '1' && text.charAt(pos) <= '9') {
            while (pos < length && text.charAt(pos) >= '0' && text.charAt(pos) <= '9') {
                pos++;
            }
        } else {
            throw new IllegalArgumentException("Invalid JSON number.");
        }
        boolean isFloat = false;
        if (pos < length && text.charAt(pos) == '.') {
            isFloat = true;
            pos++;
            if (pos >= length || text.charAt(pos) < '0' || text.charAt(pos) > '9') {
                throw new IllegalArgumentException("Invalid fraction in JSON number.");
            }
            while (pos < length && text.charAt(pos) >= '0' && text.charAt(pos) <= '9') {
                pos++;
            }
        }
        if (pos < length && (text.charAt(pos) == 'e' || text.charAt(pos) == 'E')) {
            isFloat = true;
            pos++;
            if (pos < length && (text.charAt(pos) == '+' || text.charAt(pos) == '-')) {
                pos++;
            }
            if (pos >= length || text.charAt(pos) < '0' || text.charAt(pos) > '9') {
                throw new IllegalArgumentException("Invalid exponent in JSON number.");
            }
            while (pos < length && text.charAt(pos) >= '0' && text.charAt(pos) <= '9') {
                pos++;
            }
        }
        String raw = text.substring(start, pos);
        if (!isFloat) {
            try {
                return Long.parseLong(raw);
            } catch (NumberFormatException overflow) {
                // Fall through to finite Double parsing if integer exceeds signed 64-bit.
            }
        }
        double value = Double.parseDouble(raw);
        if (!Double.isFinite(value)) {
            throw new IllegalArgumentException("Bundle numbers must be finite.");
        }
        return value;
    }

    private void skipWhitespace() {
        while (pos < length) {
            char ch = text.charAt(pos);
            if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') {
                pos++;
            } else {
                break;
            }
        }
    }
}
