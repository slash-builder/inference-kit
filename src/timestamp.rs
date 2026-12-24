//! Minimal RFC 3339 UTC timestamp formatting from [`std::time::SystemTime`].
//!
//! Replaces the unmaintained `chrono` dependency, which was only used to stamp `CacheStats`. The output matches
//! `chrono::DateTime::<Utc>::to_rfc3339()`: `YYYY-MM-DDTHH:MM:SS[.fff[fff[fff]]]+00:00`, where the fractional part is
//! omitted when zero and otherwise has 3, 6 or 9 digits.

use std::time::{SystemTime, UNIX_EPOCH};

/// The current time as an RFC 3339 UTC string.
pub(crate) fn now_rfc3339() -> String {
    format_rfc3339(SystemTime::now())
}

/// Format `t` as RFC 3339 UTC. Times before the Unix epoch are clamped to the epoch.
pub(crate) fn format_rfc3339(t: SystemTime) -> String {
    let d = t.duration_since(UNIX_EPOCH).unwrap_or_default();
    format_unix(d.as_secs(), d.subsec_nanos())
}

fn format_unix(secs: u64, nanos: u32) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let (y, m, d) = civil_from_days(days);
    let (hh, mm, ss) = (rem / 3600, (rem % 3600) / 60, rem % 60);
    let frac = if nanos == 0 {
        String::new()
    } else if nanos / 1_000_000 * 1_000_000 == nanos {
        format!(".{:03}", nanos / 1_000_000)
    } else if nanos / 1_000 * 1_000 == nanos {
        format!(".{:06}", nanos / 1_000)
    } else {
        format!(".{nanos:09}")
    };
    format!("{y:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}{frac}+00:00")
}

/// Howard Hinnant's `civil_from_days`: days since 1970-01-01 to (year, month, day) in the proleptic Gregorian calendar.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097); // [0, 146096]
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let y = yoe + era * 400 + i64::from(m <= 2);
    (y, m, d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn epoch() {
        assert_eq!(format_unix(0, 0), "1970-01-01T00:00:00+00:00");
        assert_eq!(format_rfc3339(UNIX_EPOCH), "1970-01-01T00:00:00+00:00");
    }

    #[test]
    fn pre_epoch_clamps() {
        assert_eq!(
            format_rfc3339(UNIX_EPOCH - Duration::from_secs(5)),
            "1970-01-01T00:00:00+00:00"
        );
    }

    #[test]
    fn leap_years() {
        // 2000 is a leap year (divisible by 400).
        assert_eq!(format_unix(951_782_400, 0), "2000-02-29T00:00:00+00:00");
        assert_eq!(format_unix(951_868_800, 0), "2000-03-01T00:00:00+00:00");
        // 2024 is a leap year.
        assert_eq!(format_unix(1_709_164_800, 0), "2024-02-29T00:00:00+00:00");
        assert_eq!(format_unix(1_709_251_200, 0), "2024-03-01T00:00:00+00:00");
        // 2100 is not a leap year (divisible by 100, not 400): Feb 28 is followed by Mar 1.
        assert_eq!(format_unix(4_107_456_000, 0), "2100-02-28T00:00:00+00:00");
        assert_eq!(format_unix(4_107_542_400, 0), "2100-03-01T00:00:00+00:00");
    }

    #[test]
    fn end_of_year() {
        assert_eq!(format_unix(946_684_799, 0), "1999-12-31T23:59:59+00:00");
        assert_eq!(format_unix(946_684_800, 0), "2000-01-01T00:00:00+00:00");
        assert_eq!(format_unix(1_735_689_599, 0), "2024-12-31T23:59:59+00:00");
    }

    #[test]
    fn year_2026() {
        assert_eq!(format_unix(1_767_225_600, 0), "2026-01-01T00:00:00+00:00");
        assert_eq!(format_unix(1_798_070_400, 0), "2026-12-24T00:00:00+00:00");
        assert_eq!(format_unix(1_798_113_545, 0), "2026-12-24T11:59:05+00:00");
    }

    #[test]
    fn fractional_seconds_match_chrono_autosi() {
        assert_eq!(format_unix(0, 500_000_000), "1970-01-01T00:00:00.500+00:00");
        assert_eq!(
            format_unix(0, 123_456_000),
            "1970-01-01T00:00:00.123456+00:00"
        );
        assert_eq!(
            format_unix(0, 123_456_789),
            "1970-01-01T00:00:00.123456789+00:00"
        );
        assert_eq!(format_unix(0, 1), "1970-01-01T00:00:00.000000001+00:00");
    }

    #[test]
    fn now_has_rfc3339_shape() {
        let s = now_rfc3339();
        assert!(s.ends_with("+00:00"), "{s}");
        assert_eq!(s.as_bytes()[10], b'T');
        assert!(s.starts_with("20"), "{s}");
    }
}
