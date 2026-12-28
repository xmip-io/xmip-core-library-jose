//! An RSA private key that signs RS256: what a service account holds to
//! ask an authorization server for a token (RFC 7523).

use std::fmt;

use aws_lc_rs::rand::SystemRandom;
use aws_lc_rs::rsa::KeyPair;
use aws_lc_rs::signature::RSA_PKCS1_SHA256;

use crate::jws::{Algorithm, SigningKey};
use crate::{JoseError, Result};

/// The label of the PEM block a PKCS #8 private key is written in.
const LABEL: &str = "PRIVATE KEY";

/// An RSA private key, signing RS256.
pub struct RsaKey(KeyPair);

/// A private key is never shown.
impl fmt::Debug for RsaKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RsaKey").finish_non_exhaustive()
    }
}

impl RsaKey {
    /// The key in the first `PRIVATE KEY` block of `pem`, PKCS #8.
    ///
    /// # Errors
    ///
    /// Where the text holds none, or its key is not RSA, never repeating it.
    #[expect(
        clippy::map_err_ignore,
        reason = "why a private key does not read is said without anything read from it"
    )]
    pub fn from_pem(pem: &str) -> Result<Self> {
        let refused = || JoseError::new("the private key is not an RSA key in PEM, PKCS #8");
        let blocks = codec::pem::decode(LABEL, pem).map_err(|_| refused())?;
        let first = blocks.first().ok_or_else(refused)?;
        KeyPair::from_pkcs8(first).map(Self).map_err(|_| refused())
    }

    /// A key made for a test, and its PEM.
    ///
    /// # Errors
    ///
    /// Where no key could be made.
    #[cfg(any(test, feature = "test-support"))]
    pub fn drawn() -> Result<(Self, String)> {
        use aws_lc_rs::encoding::{AsDer, Pkcs8V1Der};
        let failed = |why: aws_lc_rs::error::Unspecified| JoseError::new(why.to_string());
        let pair = KeyPair::generate(aws_lc_rs::rsa::KeySize::Rsa2048).map_err(failed)?;
        let der: Pkcs8V1Der<'_> = pair.as_der().map_err(failed)?;
        let pem = codec::pem::encode(LABEL, der.as_ref());
        Ok((Self(pair), pem))
    }

    /// The modulus and exponent of its public half, big-endian: what
    /// `jwk::Key::rsa_components` takes.
    #[must_use]
    pub fn public(&self) -> (Vec<u8>, Vec<u8>) {
        use aws_lc_rs::signature::KeyPair as _;
        let public = self.0.public_key();
        (
            public.modulus().big_endian_without_leading_zero().to_vec(),
            public.exponent().big_endian_without_leading_zero().to_vec(),
        )
    }
}

impl SigningKey for RsaKey {
    fn algorithm(&self) -> Algorithm {
        Algorithm::Rs256
    }

    fn sign(&self, input: &[u8]) -> Result<Vec<u8>> {
        let mut signature = vec![0; self.0.public_modulus_len()];
        self.0
            .sign(
                &RSA_PKCS1_SHA256,
                &SystemRandom::new(),
                input,
                &mut signature,
            )
            .map_err(|failure| JoseError::new(format!("signing failed: {failure}")))?;
        Ok(signature)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jwk::Key;
    use crate::jws::{Jws, sign_compact};
    use serde_json::Map;

    #[test]
    fn a_compact_jws_an_rsa_key_signed_verifies_by_its_public_half() {
        let (_, pem) = RsaKey::drawn().expect("a key should be made");
        let key = RsaKey::from_pem(&pem).expect("its PEM should read");
        let text = sign_compact(Map::new(), b"{}", &key).expect("the key should sign");
        let jws = Jws::read_compact(&text).expect("what it signed should read");
        assert_eq!(jws.algorithm(), Some("RS256"));
        let (modulus, exponent) = key.public();
        let public = Key::rsa_components(None, &modulus, &exponent).expect("a public key");
        assert!(public.verifies(jws.signing_input.as_bytes(), &jws.signature));
        assert!(!public.verifies(b"other", &jws.signature));
    }

    #[test]
    fn a_text_that_is_no_rsa_private_key_is_refused_without_being_said() {
        let block = codec::pem::encode(LABEL, b"not a key");
        for refused in ["", "drawn-text", &block] {
            let failure = RsaKey::from_pem(refused).expect_err("no key should be read");
            assert!(failure.message.contains("not an RSA key"), "{failure}");
        }
    }
}
