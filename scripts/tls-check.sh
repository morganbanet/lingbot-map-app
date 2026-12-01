#!/usr/bin/env bash
# Check the app's phone link against NSS, the TLS library Firefox uses.
# Run inside WSL (or any Linux) while Phone Mapper is running:
#   wsl -d Ubuntu-24.04 -u root -- bash "/mnt/j/.../scripts/tls-check.sh" <pc-address> [port]
# Needs the libnss3-tools package (apt-get install libnss3-tools). The ML-KEM
# case needs NSS 3.105 or newer and is skipped on older versions.
set -u

HOST="${1:?usage: tls-check.sh <pc-address> [port]}"
PORT="${2:-8443}"
DB="sql:/tmp/phone-mapper-nssdb"
mkdir -p /tmp/phone-mapper-nssdb
certutil -N -d "${DB}" --empty-password 2>/dev/null

failures=0
check() {
    local label="$1"
    shift
    local output
    # -o accepts the self-signed certificate, as a user does once in the browser.
    output="$(printf 'GET /capture.js HTTP/1.0\r\n\r\n' \
        | timeout 20 tstclnt -h "${HOST}" -p "${PORT}" -d "${DB}" -V tls1.2:tls1.3 -o "$@" 2>&1)"
    if grep -q "phoneMapper" <<<"${output}"; then
        printf 'ok    %s\n' "${label}"
    elif grep -q "Bad group specified" <<<"${output}"; then
        printf 'skip  %s (this NSS is too old)\n' "${label}"
    else
        failures=$((failures + 1))
        printf 'FAIL  %s\n      %s\n' "${label}" \
            "$(grep -E 'SSL_ERROR|SEC_ERROR|PR_[A-Z_]+_ERROR' <<<"${output}" | grep -v IN_PROGRESS | tail -1)"
    fi
}

# -e is middlebox compatibility mode, which browsers use: a 32-byte session ID.
# NSS offers a key share for the first group only, so any list that does not
# start with P256 makes the server send a HelloRetryRequest.
check "Firefox: ML-KEM first, compat mode (HelloRetryRequest)"  -e -I x25519mlkem768,x25519,P256,P384,P521
check "Firefox with ECH grease"                                 -e -i 100 -I x25519mlkem768,x25519,P256,P384,P521
check "x25519 first, compat mode (HelloRetryRequest)"           -e -I x25519,P256
check "x25519 first with ECH grease"                            -e -i 100 -I x25519,P256
check "P-256 share offered, compat mode"                        -e -I P256,x25519
check "empty session ID, P-256 share offered"                   -I P256,x25519
check "empty session ID, x25519 first (HelloRetryRequest)"      -I x25519,P256

echo "${failures} failure(s)"
exit "${failures}"
