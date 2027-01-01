use automl::utils::{CsvError, load_labeled_csv};
use smartcore::linalg::basic::arrays::Array;

#[test]
fn separates_features_and_target() {
    let (x, y) = load_labeled_csv("tests/fixtures/supervised_sample.csv", 2).unwrap();
    assert_eq!(x.shape(), (3, 2));
    let expected_y = [3.0, 6.0, 9.0];
    for (actual, expected) in y.iter().zip(expected_y) {
        assert!((*actual - expected).abs() < f64::EPSILON);
    }
    assert!((*x.get((0, 0)) - 1.0).abs() < f64::EPSILON);
    assert!((*x.get((2, 1)) - 8.0).abs() < f64::EPSILON);
}

#[test]
fn errors_on_bad_path() {
    let err = load_labeled_csv("tests/fixtures/does_not_exist.csv", 0).unwrap_err();
    assert!(matches!(err, CsvError::Io(_)));
}

#[test]
fn errors_on_non_numeric() {
    let err = load_labeled_csv("tests/fixtures/non_numeric_labeled.csv", 2).unwrap_err();
    match err {
        CsvError::Parse(parse_err) => {
            let message = parse_err.to_string();
            assert!(message.contains("row 2"), "unexpected message: {message}");
            assert!(
                message.contains("column 2"),
                "unexpected message: {message}"
            );
        }
        other => panic!("expected parse error, got {other}"),
    }
}

#[test]
fn errors_when_record_disagrees_with_header_width() {
    for (file, target_col, actual_width) in [
        ("header_width_mismatch.csv", 1, 2),
        ("header_width_target_only.csv", 0, 1),
        ("header_width_non_numeric.csv", 0, 2),
    ] {
        let err = load_labeled_csv(format!("tests/fixtures/{file}"), target_col).unwrap_err();
        assert!(
            matches!(&err, CsvError::Shape(message)
                if message == &format!("row 1: expected 3 columns but found {actual_width}")),
            "{file}: {err}"
        );
    }
}

#[test]
fn errors_on_inconsistent_rows() {
    let err = load_labeled_csv("tests/fixtures/inconsistent_labeled.csv", 2).unwrap_err();
    match err {
        CsvError::Shape(message) => {
            assert!(message.contains("row 2"), "unexpected message: {message}");
            assert!(
                message.contains("out of bounds"),
                "unexpected message: {message}"
            );
        }
        other => panic!("expected shape error, got {other}"),
    }
}

#[test]
fn errors_when_target_column_out_of_range() {
    let err = load_labeled_csv("tests/fixtures/supervised_sample.csv", 5).unwrap_err();
    match err {
        CsvError::Shape(message) => {
            assert!(message.contains("row 1"), "unexpected message: {message}");
            assert!(
                message.contains("out of bounds"),
                "unexpected message: {message}"
            );
        }
        other => panic!("expected shape error, got {other}"),
    }
}
