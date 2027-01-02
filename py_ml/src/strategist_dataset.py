"""Brain 2 (Strategist) universal multi-format QLoRA dataset builder for NeuroFuzz v2.1.

Supports two modes:
  1. Single-target mode (`build_strategist_examples`) for custom/proprietary libraries.
  2. Universal multi-format mode (`build_universal_dataset`) spanning 8 distinct C/C++
     parser families (text grammars, scripting, binary chunks, compression, ASN.1/DER,
     and audio containers) while holding out 2 completely unseen families (`libtiff`,
     `poppler`) strictly for zero-shot generalization benchmarks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

SYSTEM_PROMPT = (
    "You are NeuroFuzz Brain 2 (Strategist), an offline security-testing assistant. "
    "Given a target parser name, sample corpus seeds, and optional harness context, "
    "output strictly valid JSON with two keys: "
    "`tokens` (list of short ASCII/hex format tokens to add to the fuzzer dictionary) and "
    "`seeds_hex` (list of hex-encoded structural boundary inputs to break coverage stalls)."
)

TOKEN_RE = re.compile(rb"[A-Za-z0-9_\-/:;{}\[\]<>=\"'\\]{2,24}")

TRAIN_FAMILIES: tuple[str, ...] = (
    "cjson",
    "libxml2",
    "sqlite3",
    "lua",
    "libpng",
    "zlib",
    "openssl",
    "libsndfile",
)

HOLDOUT_FAMILIES: tuple[str, ...] = (
    "libtiff",
    "poppler",
)


def is_noisy_blob(blob: bytes) -> bool:
    """Filters repetitive Havoc junk (e.g. 0x0e repeated 30x) while allowing zero-padded binary headers."""
    if not blob:
        return True
    if len(blob) >= 12:
        counts = Counter(blob)
        if len(counts) <= 2:
            return True
        top_byte, top_count = counts.most_common(1)[0]
        ratio = top_count / len(blob)
        # Binary headers (gzip, PNG, WAV, TIFF) legitimately contain zero padding;
        # require a higher threshold for 0x00 than for non-zero repeated bytes.
        limit = 0.85 if top_byte == 0 else 0.75
        if ratio >= limit:
            return True
    return False


def _is_noisy_token(tok: str) -> bool:
    if len(tok) < 2 or len(tok) > 24:
        return True
    if len(tok) >= 6 and Counter(tok).most_common(1)[0][1] / len(tok) >= 0.8:
        return True
    return False


def extract_candidate_tokens(samples: list[bytes], max_tokens: int = 16) -> list[str]:
    """Extracts deterministic, deduplicated structural tokens from corpus bytes."""
    counts: dict[str, int] = {}
    for blob in samples:
        if is_noisy_blob(blob):
            continue
        for match in TOKEN_RE.findall(blob[:512]):
            try:
                tok = match.decode("ascii")
            except UnicodeDecodeError:
                continue
            if _is_noisy_token(tok):
                continue
            counts[tok] = counts.get(tok, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [tok for tok, _ in ranked[:max_tokens]]


def build_strategist_examples(
    target_name: str,
    seed_blobs: list[bytes],
    harness_snippet: str = "",
    max_examples: int = 512,
    window_size: int = 4,
) -> list[dict[str, Any]]:
    """Builds deterministic QLoRA chat-format examples from coverage-expanding seeds."""
    cleaned = [b[:128] for b in seed_blobs if b and not is_noisy_blob(b)]
    if not cleaned:
        cleaned = [b[:128] for b in seed_blobs if b]
    if not cleaned:
        return []

    examples: list[dict[str, Any]] = []
    step = max(1, window_size // 2)
    for start in range(0, len(cleaned), step):
        if len(examples) >= max_examples:
            break
        context_seeds = cleaned[start : start + window_size]
        next_seeds = cleaned[start + window_size : start + window_size + 2]
        if not next_seeds:
            next_seeds = context_seeds[-1:]

        tokens = extract_candidate_tokens(context_seeds + next_seeds, max_tokens=8)
        user_payload = {
            "target": target_name,
            "stalled_corpus_samples_hex": [s[:64].hex() for s in context_seeds],
            "harness_excerpt": harness_snippet[:400],
        }
        assistant_payload = {
            "tokens": tokens,
            "seeds_hex": [s[:64].hex() for s in next_seeds],
        }
        examples.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": json.dumps(user_payload, sort_keys=True)},
                    {"role": "assistant", "content": json.dumps(assistant_payload, sort_keys=True)},
                ]
            }
        )
    return examples


# Curated multi-format parser specifications for universal Brain 2 training & zero-shot holdout.
# Each family exposes realistic C/C++ harness excerpts and 3 stall-progression stages:
#   stage 0: early syntax/magic plateau
#   stage 1: mid-grammar / secondary-chunk plateau
#   stage 2: deep edge-case / numeric-overflow / malformed-trailer plateau
_FAMILY_SPECS: dict[str, dict[str, Any]] = {
    "cjson": {
        "harnesses": [
            'cJSON* root = cJSON_ParseWithLength(buf, len); if (root) { cJSON_PrintUnformatted(root); cJSON_Delete(root); }',
            'cJSON* root = cJSON_Parse(buf); if (root) { cJSON_GetObjectItemCaseSensitive(root, "key"); cJSON_Delete(root); }',
            'const char* end = NULL; cJSON* r = cJSON_ParseWithOpts(buf, &end, 1); if (r) cJSON_Delete(r);',
        ],
        "stages": [
            {
                "stalled": [b"{}", b"[]", b'{"a":1}', b"[1,2]", b'"hi"'],
                "tokens": ["null", "true", "false", "-0", "1e309", "\\u0000", "\\/", "\\b"],
                "seeds": [
                    b'{"k":[null,true,false,-0,1e309]}',
                    b'{"s":"\\u0000\\u001f\\n\\t\\"\\\\"}',
                    b'{"a":{"b":{"c":[-1e-400,0.0]}}}',
                    b'[{"":true},{"key":false}]',
                    b'[null,-0,1e+999,1e-999]',
                    b'{"u":"\\ud83d\\ude00"}',
                ],
            },
            {
                "stalled": [
                    b'{"a":true,"b":false}',
                    b"[null,1,2,3]",
                    b'{"nested":{"x":42}}',
                    b'"hello\\nworld"',
                ],
                "tokens": ["\\ud800", "\\udfff", "1e-324", "-1e309", "[[[[", "]]]]", "/*c*/", "NaN"],
                "seeds": [
                    b"[[[[[[[[[[[[[[[[0]]]]]]]]]]]]]]]]",
                    b'{"bad":"\\ud800\\udc00\\udfff"}',
                    b'{"num":1.7976931348623157e308}',
                    b'{"a":1,"a":2,"a":null}',
                    b'{"dup":[1,2,],}',
                    b"/*comment*/{\"x\":-1e309}",
                ],
            },
            {
                "stalled": [
                    b'{"s":"\\u0000"}',
                    b"[1e309,-0,null]",
                    b"[[[[1]]]]",
                    b'{"k":"v","n":123.45e6}',
                ],
                "tokens": ["\\uFFFF", "99999999999999999999", "Infinity", "\\f", "\\r", "{{", "}}"],
                "seeds": [
                    b'{"a":{"b":{"c":{"d":{"e":{"f":1}}}}}}',
                    b'{"esc":"\\uFFFF\\u0001\\f\\r\\b\\/"}',
                    b"[9876543210987654321098765432109876543210]",
                    b'{"x":Infinity,"y":-Infinity}',
                    b'{"k":"unterminated\\u12',
                    b'[{"a":[{"b":[{"c":[{"d":[1,2,3]}]}]}]}]',
                ],
            },
        ],
    },
    "libxml2": {
        "harnesses": [
            'xmlDocPtr doc = xmlReadMemory((const char*)data, len, "fuzz.xml", NULL, XML_PARSE_RECOVER); xmlFreeDoc(doc);',
            'xmlParserCtxtPtr ctxt = xmlNewParserCtxt(); xmlDocPtr d = xmlCtxtReadMemory(ctxt, buf, len, "", NULL, XML_PARSE_DTDLOAD);',
            'xmlSchemaParserCtxtPtr sp = xmlSchemaNewMemParserCtxt(buf, len); xmlSchemaPtr s = xmlSchemaParse(sp);',
        ],
        "stages": [
            {
                "stalled": [b"<a/>", b"<a>1</a>", b"<root><x/></root>", b"<a b='1'/>"],
                "tokens": ["<?xml", "<!DOCTYPE", "<!ENTITY", "<![CDATA[", "xmlns:", "encoding=", "version=", "-->"],
                "seeds": [
                    b'<?xml version="1.0" encoding="UTF-8"?><a/>',
                    b"<!DOCTYPE a [<!ELEMENT a (#PCDATA)>]><a>x</a>",
                    b"<a><![CDATA[<not><a/>tag]]></a>",
                    b'<a xmlns:p="http://x"><p:b p:k="1"/></a>',
                    b"<?pi target data?><!--comment--><r/>",
                    b'<!DOCTYPE r [<!ENTITY e "val">]><r>&e;</r>',
                ],
            },
            {
                "stalled": [
                    b'<?xml version="1.0"?><r/>',
                    b"<a><![CDATA[hi]]></a>",
                    b'<a xmlns="urn:x"><b/></a>',
                    b"<!--c--><r>text</r>",
                ],
                "tokens": ["<!ATTLIST", "<!NOTATION", "SYSTEM", "PUBLIC", "NDATA", "&#x", "&#0;", "INCLUDE"],
                "seeds": [
                    b'<!DOCTYPE a [<!ATTLIST a id ID #IMPLIED>]><a id="x"/>',
                    b"<!DOCTYPE a [<!ENTITY % p '<!ELEMENT a ANY>'>%p;]><a/>",
                    b"<a>&#x41;&#65;&#x10FFFF;</a>",
                    b'<!DOCTYPE a SYSTEM "file:///x"><a/>',
                    b'<a xml:space="preserve" xml:lang="en">  </a>',
                    b"<a><![CDATA[]]]]><![CDATA[>]]></a>",
                ],
            },
            {
                "stalled": [
                    b'<!DOCTYPE a [<!ENTITY x "1">]><a>&x;</a>',
                    b'<a xmlns:x="u"><x:b/></a>',
                    b"<a>&#x41;</a>",
                    b"<?xml version='1.1'?><a/>",
                ],
                "tokens": ["<![IGNORE[", "standalone=", "xsi:type", "IDREFS", "NMTOKENS", "UTF-16", "]]>", "&amp;"],
                "seeds": [
                    b'<?xml version="1.0" standalone="no"?><a x="&amp;&lt;"/>',
                    b"<!DOCTYPE a [<!ENTITY a '&b;'><!ENTITY b '&a;'>]><a>&a;</a>",
                    b"<a:b:c xmlns:a='http://1' a:k='1'><a:d/></a:b:c>",
                    b"\xff\xfe<\x00a\x00/\x00>\x00",
                    b"<a><b><c><d><e><f><g/></f></e></d></c></b></a>",
                    b"<!DOCTYPE a [<!NOTATION n PUBLIC 'p'>]><a/>",
                ],
            },
        ],
    },
    "sqlite3": {
        "harnesses": [
            'sqlite3* db = NULL; sqlite3_open(":memory:", &db); sqlite3_exec(db, sql, NULL, NULL, NULL); sqlite3_close(db);',
            'sqlite3_stmt* st = NULL; sqlite3_prepare_v2(db, sql, len, &st, NULL); while (sqlite3_step(st)==SQLITE_ROW){} sqlite3_finalize(st);',
            'sqlite3_exec(db, "PRAGMA integrity_check;", NULL, NULL, NULL); sqlite3_exec(db, sql, cb, NULL, NULL);',
        ],
        "stages": [
            {
                "stalled": [b"SELECT 1;", b"CREATE TABLE t(a);", b"INSERT INTO t VALUES(1);", b"SELECT * FROM t;"],
                "tokens": ["PRAGMA", "WITH", "RECURSIVE", "TRIGGER", "VIRTUAL", "INDEX", "UNION", "HAVING"],
                "seeds": [
                    b"WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c LIMIT 5) SELECT * FROM c;",
                    b"CREATE TABLE t(a INT PRIMARY KEY,b TEXT); CREATE INDEX i ON t(b);",
                    b"PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON; SELECT 1;",
                    b"SELECT a,COUNT(*) FROM (SELECT 1 a UNION SELECT 2) GROUP BY a HAVING COUNT(*)>0;",
                    b"CREATE TRIGGER tr AFTER INSERT ON t BEGIN SELECT 1; END;",
                    b"SELECT CAST(X'deadbeef' AS TEXT), typeof(NULL);",
                ],
            },
            {
                "stalled": [
                    b"CREATE TABLE t(a INT,b TEXT);",
                    b"SELECT 1 UNION SELECT 2;",
                    b"PRAGMA table_info(t);",
                    b"SELECT coalesce(NULL,1);",
                ],
                "tokens": ["WINDOW", "OVER(", "PARTITION", "FTS5", "RTREE", "WITHOUT", "ROWID", "UPSERT"],
                "seeds": [
                    b"SELECT row_number() OVER(PARTITION BY a ORDER BY b) FROM (SELECT 1 a,2 b);",
                    b"CREATE TABLE t(k INT PRIMARY KEY,v) WITHOUT ROWID; INSERT INTO t VALUES(1,2) ON CONFLICT DO NOTHING;",
                    b"CREATE VIRTUAL TABLE f USING fts5(body); INSERT INTO f VALUES('alpha beta');",
                    b"SELECT json_extract('{\"a\":[1,2]}','$.a[1]');",
                    b"SAVEPOINT s1; CREATE TEMP TABLE x(a); ROLLBACK TO s1;",
                    b"EXPLAIN QUERY PLAN SELECT 1 WHERE 1 IN (1,2,3);",
                ],
            },
            {
                "stalled": [
                    b"WITH c(x) AS (SELECT 1) SELECT * FROM c;",
                    b"CREATE INDEX i ON t(a);",
                    b"SELECT json_object('k',1);",
                    b"PRAGMA integrity_check;",
                ],
                "tokens": ["GENERATED", "ALWAYS", "STORED", "VACUUM", "ATTACH", "RETURNING", "COLLATE", "NOCASE"],
                "seeds": [
                    b"CREATE TABLE t(a INT,b INT GENERATED ALWAYS AS (a*2) STORED);",
                    b"INSERT INTO t VALUES(1) RETURNING *,rowid;",
                    b"SELECT 'a' COLLATE NOCASE = 'A', printf('%.*s',9,'x');",
                    b"ATTACH ':memory:' AS m; CREATE TABLE m.t(a); DETACH m;",
                    b"VACUUM; REINDEX; ANALYZE; PRAGMA quick_check;",
                    b"SELECT 9223372036854775807+1, -9223372036854775808/-1;",
                ],
            },
        ],
    },
    "lua": {
        "harnesses": [
            'lua_State* L = luaL_newstate(); luaL_openlibs(L); if (luaL_loadbuffer(L, buf, len, "f") == 0) lua_pcall(L, 0, 0, 0); lua_close(L);',
            'lua_State* L = luaL_newstate(); luaL_loadbufferx(L, buf, len, "fuzz", "bt"); lua_close(L);',
        ],
        "stages": [
            {
                "stalled": [b"return 1", b"local x=1", b"a={1,2}", b"if true then end"],
                "tokens": ["function", "coroutine", "setmetatable", "__index", "__gc", "pcall", "load", "..."],
                "seeds": [
                    b"local t=setmetatable({},{__index=function(_,k) return k end}); return t.x",
                    b"local function f(...) return select('#',...) end; f(1,2,3)",
                    b"local co=coroutine.create(function() coroutine.yield(1) end); coroutine.resume(co)",
                    b"local s=[=[long [[nested]] string]=]; return #s",
                    b"local a,b=pcall(function() error('e') end); return a,b",
                    b"for k,v in pairs({a=1,b=2}) do local _=k..v end",
                ],
            },
            {
                "stalled": [
                    b"local function f(x) return x+1 end",
                    b"local t={a=1,b=2}",
                    b"local s=[[abc]]",
                    b"return pcall(tonumber,'12')",
                ],
                "tokens": ["__tostring", "__newindex", "__add", "string.pack", "utf8.char", "goto", "::lbl::", "0x1p-2"],
                "seeds": [
                    b"local b=string.pack('>I4z',42,'hi'); return string.unpack('>I4z',b)",
                    b"local x=0x1.fp+10; return x//3, x~1, x<<2",
                    b"local i=0; ::top:: i=i+1; if i<3 then goto top end",
                    b"local t=setmetatable({},{__gc=function() end}); collectgarbage()",
                    b"return string.gsub('a1b2','(%a)(%d)','%2%1')",
                    b"return utf8.len(utf8.char(65,0x1F600))",
                ],
            },
            {
                "stalled": [
                    b"local b=string.pack('i4',1)",
                    b"local t=setmetatable({},{__index={}})",
                    b"return 0x1p4",
                    b"::a:: return 0",
                ],
                "tokens": ["\\x1bLua", "debug.sethook", "string.dump", "xpcall", "<const>", "<close>", "load(", "math.huge"],
                "seeds": [
                    b"\x1bLua\x54\x00\x19\x93\r\n\x1a\n\x04\x08\x08\x78\x56",
                    b"local d=string.dump(function(a) return a+1 end,true); return load(d)(2)",
                    b"local x <const> = 1; local y <close> = setmetatable({},{__close=function() end})",
                    b"return xpcall(function() error({}) end, function(e) return e end)",
                    b"local f=function(n) return n>0 and n or 0 end; return f(math.huge)",
                    b"local a={} for i=1,8 do a[i]=function() return i end end",
                ],
            },
        ],
    },
    "libpng": {
        "harnesses": [
            'png_structp p = png_create_read_struct(PNG_LIBPNG_VER_STRING, 0, 0, 0); png_set_read_fn(p, &io, read_cb); png_read_png(p, info, 0, 0);',
            'png_image img = {.version = PNG_IMAGE_VERSION}; if (png_image_begin_read_from_memory(&img, data, len)) png_image_finish_read(&img, 0, buf, 0, 0);',
        ],
        "stages": [
            {
                "stalled": [
                    b"\x89PNG\r\n\x1a\n",
                    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00",
                    b"\x89PNG\r\n\x1a\n\x00\x00\x00\x00IEND\xaeB`\x82",
                ],
                "tokens": ["IHDR", "PLTE", "IDAT", "IEND", "tRNS", "gAMA", "cHRM", "sRGB"],
                "seeds": [
                    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x03\x00\x00\x00\x28\xcb\x34\xbb",
                    b"\x89PNG\r\n\x1a\n\x00\x00\x00\x03PLTE\xff\x00\x00\x19\xe2\x09\x37\x00\x00\x00\x01tRNS\x00",
                    b"\x89PNG\r\n\x1a\n\x00\x00\x00\x04gAMA\x00\x00\xb1\x8f\x0b\xfc\x61\x05",
                    b"\x89PNG\r\n\x1a\n\x00\x00\x00\x01sRGB\x00\xae\xce\x1c\xe9",
                    b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0aIDAT\x78\x9c\x63\x60\x00\x00\x00\x02\x00\x01",
                    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x02\x00\x00\x00\x02\x10\x06\x00\x00\x01",
                ],
            },
            {
                "stalled": [
                    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde",
                    b"\x89PNG\r\n\x1a\n\x00\x00\x00\x03PLTE\x00\xff\x00",
                    b"\x89PNG\r\n\x1a\n\x00\x00\x00\x04gAMA\x00\x00\xb1\x8f",
                ],
                "tokens": ["zTXt", "iTXt", "tEXt", "iCCP", "pHYs", "sPLT", "bKGD", "hIST"],
                "seeds": [
                    b"\x89PNG\r\n\x1a\n\x00\x00\x00\x09pHYs\x00\x00\x0b\x13\x00\x00\x0b\x13\x01",
                    b"\x89PNG\r\n\x1a\n\x00\x00\x00\x09tEXtKey\x00Value",
                    b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0bzTXtK\x00\x00\x78\x9c\x63\x00\x00\x00\x01\x00\x01",
                    b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0ciCCPicc\x00\x00\x78\x9c\x63\x00",
                    b"\x89PNG\r\n\x1a\n\x00\x00\x00\x06bKGD\x00\xff\x00\x00\x00\xff",
                    b"\x89PNG\r\n\x1a\n\x00\x00\x00\x07tIME\x07\xea\x01\x02\x03\x04\x05",
                ],
            },
            {
                "stalled": [
                    b"\x89PNG\r\n\x1a\n\x00\x00\x00\x09pHYs\x00\x00\x0b\x13\x00\x00\x0b\x13\x01",
                    b"\x89PNG\r\n\x1a\n\x00\x00\x00\x09tEXtKey\x00Val",
                    b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0aIDAT\x78\x9c\x63\x60\x00\x00\x00\x02\x00\x01",
                ],
                "tokens": ["eXIf", "sBIT", "oFFs", "pCAL", "sCAL", "acTL", "fcTL", "fdAT"],
                "seeds": [
                    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x7f\xff\xff\xff\x00\x00\x00\x01\x08\x06\x00\x00\x00",
                    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x00\x00\x00\x00\x01\x01\x00\x00\x00\x01",
                    b"\x89PNG\r\n\x1a\n\x00\x00\x00\x04sBIT\x08\x08\x08\x08\x7c\x08\x64\x88",
                    b"\x89PNG\r\n\x1a\n\x00\x00\x00\x08eXIfII*\x00\x08\x00\x00\x00",
                    b"\x89PNG\r\n\x1a\n\x00\x00\x00\x09oFFs\xff\xff\xff\xff\x00\x00\x00\x01\x00",
                    b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dsPLTpal\x00\x08\x00\x00\x00\x00",
                ],
            },
        ],
    },
    "zlib": {
        "harnesses": [
            'z_stream s = {}; inflateInit2(&s, 47); s.next_in = (Bytef*)data; s.avail_in = len; inflate(&s, Z_FINISH); inflateEnd(&s);',
            'uLongf dst_len = sizeof(out); uncompress(out, &dst_len, data, len);',
        ],
        "stages": [
            {
                "stalled": [b"\x78\x9c\x03\x00\x00\x00\x00\x01", b"\x78\x01\x01\x00\x00\xff\xff\x00\x00\x00\x01"],
                "tokens": ["x\\x9c", "x\\xda", "x\\x01", "x\\xbb", "\\x1f\\x8b", "\\x08\\x08", "\\x08\\x04", "\\x08\\x10"],
                "seeds": [
                    b"\x78\xda\x63\x60\x60\x60\x00\x00\x00\x04\x00\x01",
                    b"\x78\x01\x01\x04\x00\xfb\xfftest\x04\x5d\x01\xc1",
                    b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\x03\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00",
                    b"\x1f\x8b\x08\x08\x00\x00\x00\x00\x00\x03name.txt\x00\x03\x00",
                    b"\x78\xbb\x00\x00\x00\x01\x03\x00\x00\x00\x00\x01",
                    b"\x78\x9c\x4b\xcb\xcf\x07\x00\x02\x82\x01\x45",
                ],
            },
            {
                "stalled": [
                    b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\x03\x03\x00",
                    b"\x78\xda\x63\x60\x00\x00\x00\x02\x00\x01",
                    b"\x78\x9c\x01\x02\x00\xfd\xffab",
                ],
                "tokens": ["FEXTRA", "FNAME", "FCOMMENT", "FHCRC", "DEFLATE", "GZIP", "DICT", "SYNC"],
                "seeds": [
                    b"\x1f\x8b\x08\x04\x00\x00\x00\x00\x00\xff\x04\x00AB\x00\x00\x03\x00",
                    b"\x1f\x8b\x08\x10\x00\x00\x00\x00\x00\xffcomment\x00\x03\x00",
                    b"\x1f\x8b\x08\x02\x00\x00\x00\x00\x00\xff\x00\x00\x03\x00",
                    b"\x78\x9c\x00\x00\x00\xff\xff\x00\x00\x00\xff\xff\x03\x00",
                    b"\x78\x9c\xed\xc1\x01\x01\x00\x00\x00\x80\x90\xfe\xaf\x6e\x48\x40",
                    b"\x08\x1d\x03\x00\x00\x00\x00\x01",
                ],
            },
            {
                "stalled": [
                    b"\x1f\x8b\x08\x04\x00\x00\x00\x00\x00\xff\x02\x00ab",
                    b"\x78\x9c\x00\x00\x00\xff\xff\x03\x00",
                    b"\x78\xbb\x00\x00\x00\x01\x03\x00",
                ],
                "tokens": ["Z_SYNC_FLUSH", "Z_FULL_FLUSH", "RAW", "HUFF", "DIST", "BTYPE3", "ADLER32", "CRC32"],
                "seeds": [
                    b"\x78\x9c\x05\x00\x00\x00\x00\x00\x00\x00",
                    b"\x78\x9c\x07\x00\x00\xff\xff",
                    b"\x1f\x8b\x08\x1e\x00\x00\x00\x00\x00\xff\x02\x00XYf\x00c\x00\x12\x34\x03\x00",
                    b"\x78\x9c\x73\x74\x72\x76\x71\x75\x73\x07\x00\x09\x1d\x02\x04",
                    b"\x78\x5e\x01\x00\x00\xff\xff\x01\x00\x00\xff\xff\x03\x00",
                    b"\x1f\x8b\x08\x00\xff\xff\xff\xff\x02\xff\x03\x00\x00\x00\x00\x00\xff\xff\xff\xff",
                ],
            },
        ],
    },
    "openssl": {
        "harnesses": [
            'const unsigned char* p = data; X509* x = d2i_X509(NULL, &p, len); if (x) X509_free(x);',
            'BIO* b = BIO_new_mem_buf(data, len); X509* x = PEM_read_bio_X509(b, NULL, NULL, NULL); BIO_free(b);',
            'const unsigned char* p = data; ASN1_TYPE* a = d2i_ASN1_TYPE(NULL, &p, len); if (a) ASN1_TYPE_free(a);',
        ],
        "stages": [
            {
                "stalled": [
                    b"\x30\x00",
                    b"\x30\x03\x02\x01\x00",
                    b"\x30\x06\x06\x04\x2a\x86\x48\x86",
                ],
                "tokens": ["-----BEGIN", "-----END", "CERTIFICATE", "PRIVATE KEY", "RSA", "EC", "OID", "UTF8"],
                "seeds": [
                    b"\x30\x0e\x30\x08\x06\x03\x55\x04\x03\x0c\x01a\x02\x02\x01\x00",
                    b"\x30\x0c\xa0\x03\x02\x01\x02\x02\x01\x01\x30\x02\x05\x00",
                    b"\x30\x80\x02\x01\x01\x04\x02ab\x00\x00",
                    b"-----BEGIN CERTIFICATE-----\nMAA=\n-----END CERTIFICATE-----\n",
                    b"\x30\x0b\x17\x0926010100Z",
                    b"\x30\x0a\x03\x04\x00\x01\x02\x03\x05\x00",
                ],
            },
            {
                "stalled": [
                    b"\x30\x0c\xa0\x03\x02\x01\x02\x02\x01\x01\x30\x02\x05\x00",
                    b"\x30\x80\x02\x01\x01\x00\x00",
                    b"-----BEGIN CERTIFICATE-----\nMAA=\n-----END CERTIFICATE-----",
                ],
                "tokens": ["X509", "PKCS7", "CMS", "CRL", "OCSP", "Proc-Type:", "DEK-Info:", "GENERALIZED"],
                "seeds": [
                    b"\x30\x13\xa3\x11\x30\x0f\x30\x0d\x06\x03\x55\x1d\x11\x01\x01\xff\x04\x03\x30\x01\x00",
                    b"\x30\x11\x18\x0f20270102000000Z",
                    b"\x30\x0d\x06\x09\x2a\x86\x48\x86\xf7\x0d\x01\x01\x0b\x05\x00",
                    b"-----BEGIN X509 CRL-----\nMAMCAQA=\n-----END X509 CRL-----\n",
                    b"\x30\x82\x00\x08\x02\x06\x00\xff\xff\xff\xff\xff",
                    b"\x30\x0e\x1e\x06\x00a\x00b\x00c\x13\x04test",
                ],
            },
            {
                "stalled": [
                    b"\x30\x82\x00\x05\x02\x03\x01\x00\x01",
                    b"\x30\x11\x18\x0f20270102000000Z",
                    b"\x30\x0d\x06\x09\x2a\x86\x48\x86\xf7\x0d\x01\x01\x0b\x05\x00",
                ],
                "tokens": ["ASN1", "EOC", "BER", "EXT", "SAN", "URI", "DNS", "IP"],
                "seeds": [
                    b"\x30\x84\x7f\xff\xff\xff\x02\x01\x01",
                    b"\x30\x80\x30\x80\x30\x80\x04\x01a\x00\x00\x00\x00\x00\x00",
                    b"\x30\x0c\x06\x08\x81\x80\x80\x80\x80\x80\x80\x01\x05\x00",
                    b"\x30\x0a\x03\x02\x08\xff\x02\x04\x80\x00\x00\x00",
                    b"\x30\x0f\xa0\x0d\x86\x0bhttp://a.b/",
                    b"-----BEGIN PKCS7-----\nMII=\n-----END PKCS7-----\n",
                ],
            },
        ],
    },
    "libsndfile": {
        "harnesses": [
            'SF_INFO info = {}; SNDFILE* sf = sf_open_virtual(&vio, SFM_READ, &info, &mem); if (sf) { sf_readf_float(sf, out, 64); sf_close(sf); }',
            'SF_INFO info = {}; SNDFILE* sf = sf_open_virtual(&vio, SFM_READ, &info, &mem); if (sf) { sf_command(sf, SFC_GET_CUE_COUNT, &c, sizeof(c)); sf_close(sf); }',
        ],
        "stages": [
            {
                "stalled": [
                    b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x44\xac\x00\x00",
                    b"FORM\x00\x00\x00\x12AIFFCOMM\x00\x00\x00\x06",
                ],
                "tokens": ["RIFF", "WAVE", "fmt ", "data", "fact", "LIST", "AIFF", "fLaC"],
                "seeds": [
                    b"RIFF\x28\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x03\x00\x02\x00\x80\xbb\x00\x00\x00\xee\x02\x00\x08\x00\x20\x00data\x04\x00\x00\x00\x00\x00\x00\x00",
                    b"FORM\x00\x00\x00\x22AIFFCOMM\x00\x00\x00\x12\x00\x01\x00\x00\x00\x01\x00\x10\x40\x0e\xac\x44\x00\x00\x00\x00\x00\x00SSND\x00\x00\x00\x08",
                    b"fLaC\x80\x00\x00\x22\x10\x00\x10\x00\x00\x00\x00\x00\x00\x00\x0a\xc4\x42\xf0\x00\x00\x00\x01",
                    b".snd\x00\x00\x00\x18\x00\x00\x00\x04\x00\x00\x00\x03\x00\x00\x1f\x40\x00\x00\x00\x01\x00\x00\x00\x00",
                    b"OggS\x00\x02\x00\x00\x00\x00\x00\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00",
                    b"caff\x00\x01\x00\x00desc\x00\x00\x00\x00\x00\x00\x00\x20",
                ],
            },
            {
                "stalled": [
                    b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x03\x00\x01\x00",
                    b"fLaC\x80\x00\x00\x22\x10\x00\x10\x00",
                    b".snd\x00\x00\x00\x18\x00\x00\x00\x04\x00\x00\x00\x03",
                ],
                "tokens": ["RF64", "ds64", "bext", "cue ", "smpl", "INST", "AIFC", "ADPCM"],
                "seeds": [
                    b"RF64\xff\xff\xff\xffWAVEds64\x1c\x00\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00",
                    b"RIFF\x30\x00\x00\x00WAVEfmt \x12\x00\x00\x00\x11\x00\x01\x00\x40\x1f\x00\x00\x00\x10\x00\x00\x00\x01\x04\x00\x02\x00\xf9\x01",
                    b"RIFF\x28\x00\x00\x00WAVEcue \x04\x00\x00\x00\x01\x00\x00\x00LIST\x08\x00\x00\x00INFOINAM",
                    b"FORM\x00\x00\x00\x20AIFCFVER\x00\x00\x00\x04\xa2\x80\x51\x40COMM\x00\x00\x00\x16",
                    b"RIFF\x2c\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x07\x00\x02\x00\x40\x1f\x00\x00fact\x04\x00\x00\x00\x10\x00\x00\x00",
                    b"Creative Voice File\x1a\x1a\x00\x0a\x01\x29\x11\x00",
                ],
            },
            {
                "stalled": [
                    b"RF64\xff\xff\xff\xffWAVEds64\x1c\x00\x00\x00",
                    b"RIFF\x28\x00\x00\x00WAVEcue \x04\x00\x00\x00\x01\x00\x00\x00",
                    b"FORM\x00\x00\x00\x20AIFCFVER\x00\x00\x00\x04\xa2\x80\x51\x40",
                ],
                "tokens": ["EXTENSIBLE", "PEAK", "acid", "cart", "m3u", "W64", "MAT4", "AVR"],
                "seeds": [
                    b"RIFF\x38\x00\x00\x00WAVEfmt \x28\x00\x00\x00\xfe\xff\xff\x00\x44\xac\x00\x00\x00\x00\x00\x00\x04\x00\x20\x00",
                    b"RIFF\x24\x00\x00\x00WAVEPEAK\x10\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x80\x3f",
                    b"2BIT\x00\x00\x00\x00\xff\xff\x00\x00\x00\x01\x00\x10",
                    b"RIFF\xff\xff\xff\x7fWAVEfmt \x10\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00",
                    b"FORM\x00\x00\x00\x18AIFFMARK\x00\x00\x00\x04\x00\x01\x00\x01",
                    b".snd\xff\xff\xff\xff\xff\xff\xff\xff\x00\x00\x00\x06\x00\x00\x00\x00\x00\x00\x00\xff",
                ],
            },
        ],
    },
    # ---------------- UNSEEN ZERO-SHOT HOLDOUT FAMILIES ----------------
    "libtiff": {
        "harnesses": [
            'TIFF* tif = TIFFClientOpen("mem", "rm", &mem, rd, wr, sk, cl, sz, 0, 0); if (tif) { TIFFReadRGBAImage(tif, w, h, buf, 0); TIFFClose(tif); }',
            'TIFF* tif = TIFFStreamOpen("MemTIFF", &s); if (tif) { TIFFReadScanline(tif, buf, 0, 0); TIFFClose(tif); }',
        ],
        "stages": [
            {
                "stalled": [
                    b"II*\x00\x08\x00\x00\x00\x00\x00",
                    b"MM\x00*\x00\x00\x00\x08\x00\x00",
                ],
                "tokens": ["II*", "MM*", "II+", "IFD", "LZW", "JPEG", "TILE", "STRIP"],
                "seeds": [
                    b"II*\x00\x08\x00\x00\x00\x03\x00\x00\x01\x03\x00\x01\x00\x00\x00\x01\x00\x00\x00\x01\x01\x03\x00\x01\x00\x00\x00\x01\x00\x00\x00",
                    b"II+\x00\x08\x00\x00\x00\x10\x00\x00\x00\x00\x00\x00\x00",
                ],
            },
            {
                "stalled": [
                    b"II*\x00\x08\x00\x00\x00\x02\x00\x00\x01\x03\x00\x01\x00\x00\x00\x10\x00\x00\x00",
                    b"MM\x00*\x00\x00\x00\x08\x00\x01\x01\x03\x00\x03\x00\x00\x00\x01\x00\x05\x00\x00",
                ],
                "tokens": ["SubIFD", "EXIF", "CMYK", "YCbCr", "LogLuv", "Deflate", "PackBits", "Fax4"],
                "seeds": [
                    b"II*\x00\x08\x00\x00\x00\x02\x00\x03\x01\x03\x00\x01\x00\x00\x00\x05\x00\x00\x00\x06\x01\x03\x00\x01\x00\x00\x00\x06\x00\x00\x00",
                    b"MM\x00*\x00\x00\x00\x08\x00\x02\x01\x42\x00\x04\x00\x00\x00\x01\x00\x00\x00\x10",
                ],
            },
        ],
    },
    "poppler": {
        "harnesses": [
            'PDFDoc doc(new MemStream(buf, 0, len, Object(objNull))); if (doc.isOk()) { doc.displayPage(&out, 1, 72, 72, 0, false, true, false); }',
            'XRef xref(str, 0, 0); Object trailer = xref.getTrailerDict();',
        ],
        "stages": [
            {
                "stalled": [
                    b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n%%EOF\n",
                    b"%PDF-1.7\n1 0 obj\n<</Type /Catalog>>\nendobj\n",
                ],
                "tokens": ["xref", "trailer", "startxref", "/Root", "/Pages", "/FlateDecode", "stream", "endstream"],
                "seeds": [
                    b"%PDF-1.7\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\nxref\n0 2\ntrailer<</Root 1 0 R>>\n%%EOF",
                    b"%PDF-1.5\n1 0 obj<</Filter/FlateDecode/Length 4>>stream\n\x78\x9c\x03\x00\nendstream\nendobj",
                ],
            },
            {
                "stalled": [
                    b"%PDF-1.7\n1 0 obj<</Type/Catalog>>endobj\nxref\n0 1\ntrailer<<>>\n%%EOF",
                    b"%PDF-1.5\n1 0 obj<</Filter/FlateDecode/Length 2>>stream\n\x78\x9c\nendstream\nendobj",
                ],
                "tokens": ["/Encrypt", "/ObjStm", "/XRef", "/JBIG2Decode", "/JPXDecode", "/Font", "/Annots", "/JavaScript"],
                "seeds": [
                    b"%PDF-1.7\n1 0 obj<</Type/XRef/W[1 2 1]/Size 2/Root 2 0 R>>stream\n\x00\x00\x00\x00\nendstream\nendobj",
                    b"%PDF-1.7\n1 0 obj<</Type/ObjStm/N 1/First 4/Length 8>>stream\n2 0 <<>>\nendstream\nendobj",
                ],
            },
        ],
    },
}


def _make_chat_example(
    target: str,
    harness_excerpt: str,
    stalled_seeds: list[bytes],
    tokens: list[str],
    next_seeds: list[bytes],
) -> dict[str, Any]:
    user_payload = {
        "target": target,
        "stalled_corpus_samples_hex": [s[:64].hex() for s in stalled_seeds[:4]],
        "harness_excerpt": harness_excerpt[:400],
    }
    assistant_payload = {
        "tokens": tokens[:8],
        "seeds_hex": [s[:64].hex() for s in next_seeds[:2]],
    }
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(user_payload, sort_keys=True)},
            {"role": "assistant", "content": json.dumps(assistant_payload, sort_keys=True)},
        ]
    }


def build_universal_dataset(
    examples_per_family: int = 128,
    val_per_family: int = 16,
    seed: int = 42,
    extra_seed_dirs: dict[str, Path] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Builds balanced, noise-free multi-format train and val splits across TRAIN_FAMILIES."""
    rng = random.Random(seed)
    train_examples: list[dict[str, Any]] = []
    val_examples: list[dict[str, Any]] = []

    for family in TRAIN_FAMILIES:
        spec = _FAMILY_SPECS[family]
        harnesses: list[str] = spec["harnesses"]
        stages: list[dict[str, Any]] = spec["stages"]
        extra_clean: list[bytes] = []
        if extra_seed_dirs and family in extra_seed_dirs and extra_seed_dirs[family].is_dir():
            extra_clean = [
                b[:64]
                for b in load_warmup_inputs(extra_seed_dirs[family], limit=64)
                if not is_noisy_blob(b)
            ]

        total_needed = examples_per_family + val_per_family
        prompt_groups: dict[str, list[dict[str, Any]]] = {}
        seen_keys: set[str] = set()
        attempts = 0
        max_attempts = total_needed * 20

        def _sample_example() -> dict[str, Any]:
            stage = stages[attempts % len(stages)]
            harness = harnesses[rng.randrange(len(harnesses))] if rng.random() < 0.8 else ""

            stalled_pool = list(stage["stalled"])
            if extra_clean and rng.random() < 0.35:
                stalled_pool.append(rng.choice(extra_clean))
            k_stalled = min(len(stalled_pool), rng.choice([2, 3, 4]))
            stalled_sample = rng.sample(stalled_pool, k=k_stalled)

            tok_pool = list(stage["tokens"])
            k_toks = min(len(tok_pool), rng.choice([4, 5, 6, 7]))
            chosen_tokens = rng.sample(tok_pool, k=k_toks)

            seed_pool = list(stage["seeds"])
            k_seeds = min(len(seed_pool), 2)
            chosen_seeds = rng.sample(seed_pool, k=k_seeds)

            return _make_chat_example(
                target=family,
                harness_excerpt=harness,
                stalled_seeds=stalled_sample,
                tokens=chosen_tokens,
                next_seeds=chosen_seeds,
            )

        collected = 0
        while collected < total_needed and attempts < max_attempts:
            attempts += 1
            ex = _sample_example()
            prompt_key = ex["messages"][1]["content"]
            dedup_key = prompt_key + "||" + ex["messages"][2]["content"]
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            prompt_groups.setdefault(prompt_key, []).append(ex)
            collected += 1

        grouped_items = list(prompt_groups.items())
        rng.shuffle(grouped_items)

        # Assign whole user-prompt groups to val or train so augmented variants never cross splits
        fam_val: list[dict[str, Any]] = []
        fam_train: list[dict[str, Any]] = []
        val_prompts: set[str] = set()
        train_prompts: set[str] = set()
        remaining_groups: list[tuple[str, list[dict[str, Any]]]] = []

        for prompt_key, group_rows in grouped_items:
            if len(fam_val) + len(group_rows) <= val_per_family:
                fam_val.extend(group_rows)
                val_prompts.add(prompt_key)
            else:
                remaining_groups.append((prompt_key, group_rows))

        for prompt_key, group_rows in remaining_groups:
            if len(fam_train) + len(group_rows) <= examples_per_family:
                fam_train.extend(group_rows)
                train_prompts.add(prompt_key)

        extra_attempts = 0
        while len(fam_val) < val_per_family and extra_attempts < max_attempts:
            attempts += 1
            extra_attempts += 1
            ex = _sample_example()
            prompt_key = ex["messages"][1]["content"]
            dedup_key = prompt_key + "||" + ex["messages"][2]["content"]
            if prompt_key in train_prompts or dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            fam_val.append(ex)
            val_prompts.add(prompt_key)

        while len(fam_train) < examples_per_family and extra_attempts < max_attempts * 2:
            attempts += 1
            extra_attempts += 1
            ex = _sample_example()
            prompt_key = ex["messages"][1]["content"]
            dedup_key = prompt_key + "||" + ex["messages"][2]["content"]
            if prompt_key in val_prompts or dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            fam_train.append(ex)
            train_prompts.add(prompt_key)

        val_examples.extend(fam_val)
        train_examples.extend(fam_train)

    rng.shuffle(train_examples)
    rng.shuffle(val_examples)
    return train_examples, val_examples


def build_holdout_eval_suite() -> list[dict[str, Any]]:
    """Returns deterministic zero-shot eval prompts for unseen HOLDOUT_FAMILIES + seen probes."""
    suite: list[dict[str, Any]] = []
    for split, families in (("unseen_holdout", HOLDOUT_FAMILIES), ("seen_probe", TRAIN_FAMILIES)):
        for family in families:
            spec = _FAMILY_SPECS[family]
            for stage_idx, stage in enumerate(spec["stages"][:2]):
                suite.append(
                    {
                        "split": split,
                        "target": family,
                        "stage": stage_idx,
                        "context": {
                            "target": family,
                            "stalled_corpus_samples_hex": [
                                s[:64].hex() for s in stage["stalled"][:3]
                            ],
                            "harness_excerpt": spec["harnesses"][stage_idx % len(spec["harnesses"])],
                        },
                        "expected_tokens": list(stage["tokens"]),
                    }
                )
    return suite


def load_warmup_inputs(input_dir: Path, limit: int = 2000) -> list[bytes]:
    """Loads sorted input_*.bin (or generic seed files) from a directory."""
    files = sorted(input_dir.glob("input_*.bin"))
    if not files:
        files = sorted(p for p in input_dir.iterdir() if p.is_file() and not p.name.startswith("."))
    blobs: list[bytes] = []
    for path in files[:limit]:
        data = path.read_bytes()
        if data:
            blobs.append(data)
    return blobs


def write_jsonl(examples: list[dict[str, Any]], out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(json.dumps(ex, ensure_ascii=True) + "\n")
    return len(examples)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Brain 2 Strategist QLoRA JSONL dataset")
    parser.add_argument("--universal", action="store_true", help="Build universal 8-family dataset")
    parser.add_argument("--target", default="universal", help="Target name (single-target mode)")
    parser.add_argument("--inputs", type=Path, default=None, help="Warmup/corpus seed dir (single-target)")
    parser.add_argument("--out", required=True, type=Path, help="Destination train JSONL file")
    parser.add_argument("--val-out", type=Path, default=None, help="Optional val JSONL (universal mode)")
    parser.add_argument("--holdout-out", type=Path, default=None, help="Optional zero-shot eval JSON")
    parser.add_argument("--harness", type=Path, default=None, help="Optional target harness.cpp")
    parser.add_argument("--examples-per-family", type=int, default=128)
    parser.add_argument("--val-per-family", type=int, default=16)
    parser.add_argument("--max-examples", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.universal:
        repo_targets = Path("targets")
        extra_dirs = {
            fam: repo_targets / fam / "seeds"
            for fam in TRAIN_FAMILIES
            if (repo_targets / fam / "seeds").is_dir()
        }
        train_ex, val_ex = build_universal_dataset(
            examples_per_family=args.examples_per_family,
            val_per_family=args.val_per_family,
            seed=args.seed,
            extra_seed_dirs=extra_dirs,
        )
        n_train = write_jsonl(train_ex, args.out)
        print(
            f"Wrote {n_train} universal train examples across {len(TRAIN_FAMILIES)} families to {args.out}"
        )
        if args.val_out is not None:
            n_val = write_jsonl(val_ex, args.val_out)
            print(f"Wrote {n_val} universal val examples to {args.val_out}")
        if args.holdout_out is not None:
            suite = build_holdout_eval_suite()
            args.holdout_out.parent.mkdir(parents=True, exist_ok=True)
            args.holdout_out.write_text(json.dumps(suite, indent=2) + "\n", encoding="utf-8")
            print(f"Wrote {len(suite)} holdout/probe eval prompts to {args.holdout_out}")
        return

    if args.inputs is None:
        parser.error("--inputs is required unless --universal is set")

    harness_text = args.harness.read_text(encoding="utf-8", errors="ignore") if args.harness else ""
    blobs = load_warmup_inputs(args.inputs)
    examples = build_strategist_examples(
        target_name=args.target,
        seed_blobs=blobs,
        harness_snippet=harness_text,
        max_examples=args.max_examples,
    )
    count = write_jsonl(examples, args.out)
    print(f"Wrote {count} strategist QLoRA examples to {args.out}")


if __name__ == "__main__":
    main()
