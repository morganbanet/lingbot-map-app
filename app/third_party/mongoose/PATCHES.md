# Local changes to Mongoose 7.24

`mongoose.c` differs from the upstream 7.24 release in one place. Search for
`PHONE MAPPER PATCH` to find it. Re-apply it when updating Mongoose, unless
upstream has fixed it.

## Session ID echo in the built-in TLS 1.3 server

**Functions:** `mg_tls_server_recv_hello`, `mg_tls_server_send_hello`,
`mg_tls_server_send_hrr`, plus a `session_id_len` field in `struct tls_data`.

**Problem:** RFC 8446 section 4.1.3 requires the ServerHello (and
HelloRetryRequest) to echo the client's `legacy_session_id` exactly. Upstream
always sends a 32-byte ID, even when the client sent an empty one, in which
case it echoes 32 zero bytes. Clients that check the echo abort the handshake.
NSS, the TLS library in Firefox, reports
`SSL_ERROR_RX_MALFORMED_SERVER_HELLO`.

**Fix:** remember the length the client sent (0 or 32) and build both messages
with a session ID of that length.

**How to check:** `scripts/tls-check.sh` connects with NSS in several
configurations, including the "no compatibility mode" ones that send an empty
session ID.
