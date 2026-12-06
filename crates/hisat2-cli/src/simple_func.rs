use std::error::Error;
use std::fmt;
use std::str::FromStr;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimpleFuncType {
    Constant,
    Linear,
    Sqrt,
    Log,
}

impl SimpleFuncType {
    fn transform(self, value: f64) -> f64 {
        match self {
            Self::Constant => 0.0,
            Self::Linear => value,
            Self::Sqrt => value.sqrt(),
            Self::Log => value.ln(),
        }
    }
}

impl FromStr for SimpleFuncType {
    type Err = ParseSimpleFuncTypeError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "C" | "Constant" => Ok(Self::Constant),
            "L" | "Linear" => Ok(Self::Linear),
            "S" | "Sqrt" => Ok(Self::Sqrt),
            "G" | "Log" => Ok(Self::Log),
            _ => Err(ParseSimpleFuncTypeError {
                value: value.to_owned(),
            }),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseSimpleFuncTypeError {
    value: String,
}

impl ParseSimpleFuncTypeError {
    pub fn value(&self) -> &str {
        &self.value
    }
}

impl fmt::Display for ParseSimpleFuncTypeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "bad function type '{}'; expected C, L, S, or G",
            self.value
        )
    }
}

impl Error for ParseSimpleFuncTypeError {}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimpleFunc {
    function_type: SimpleFuncType,
    minimum: f64,
    maximum: f64,
    constant: f64,
    coefficient: f64,
}

impl SimpleFunc {
    pub const fn new(
        function_type: SimpleFuncType,
        minimum: f64,
        maximum: f64,
        constant: f64,
        coefficient: f64,
    ) -> Self {
        Self {
            function_type,
            minimum,
            maximum,
            constant,
            coefficient,
        }
    }

    pub const fn function_type(self) -> SimpleFuncType {
        self.function_type
    }

    pub const fn minimum(self) -> f64 {
        self.minimum
    }

    pub const fn maximum(self) -> f64 {
        self.maximum
    }

    pub const fn constant(self) -> f64 {
        self.constant
    }

    pub const fn coefficient(self) -> f64 {
        self.coefficient
    }

    pub fn evaluate(self, value: f64) -> f64 {
        let transformed = self.function_type.transform(value);
        self.minimum.max(
            self.maximum
                .min(self.constant + self.coefficient * transformed),
        )
    }

    pub fn evaluate_nonnegative_usize(self, value: usize) -> usize {
        debug_assert!(self.minimum >= 0.0);
        self.evaluate(value as f64).trunc() as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evaluates_all_cxx_function_types() {
        let constant = SimpleFunc::new(SimpleFuncType::Constant, 0.0, f64::MAX, 2.5, 99.0);
        let linear = SimpleFunc::new(SimpleFuncType::Linear, 0.0, f64::MAX, 2.0, 0.5);
        let sqrt = SimpleFunc::new(SimpleFuncType::Sqrt, 0.0, f64::MAX, 2.0, 0.5);
        let log = SimpleFunc::new(SimpleFuncType::Log, 0.0, f64::MAX, 2.0, 0.5);

        assert_eq!(constant.evaluate(16.0), 2.5);
        assert_eq!(linear.evaluate(16.0), 10.0);
        assert_eq!(sqrt.evaluate(16.0), 4.0);
        assert_eq!(log.evaluate(1.0), 2.0);
    }

    #[test]
    fn clamps_before_truncating_nonnegative_integer_results() {
        let lower = SimpleFunc::new(SimpleFuncType::Linear, 0.0, f64::MAX, -2.9, 0.0);
        let fractional = SimpleFunc::new(SimpleFuncType::Linear, 0.0, f64::MAX, 3.9, 0.0);
        let upper = SimpleFunc::new(SimpleFuncType::Linear, 0.0, 4.8, 10.0, 0.0);

        assert_eq!(lower.evaluate_nonnegative_usize(10), 0);
        assert_eq!(fractional.evaluate_nonnegative_usize(10), 3);
        assert_eq!(upper.evaluate_nonnegative_usize(10), 4);
    }

    #[test]
    fn parses_cxx_type_names() {
        for (value, expected) in [
            ("C", SimpleFuncType::Constant),
            ("Constant", SimpleFuncType::Constant),
            ("L", SimpleFuncType::Linear),
            ("Linear", SimpleFuncType::Linear),
            ("S", SimpleFuncType::Sqrt),
            ("Sqrt", SimpleFuncType::Sqrt),
            ("G", SimpleFuncType::Log),
            ("Log", SimpleFuncType::Log),
        ] {
            assert_eq!(value.parse(), Ok(expected));
        }
        assert_eq!(
            "linear".parse::<SimpleFuncType>().unwrap_err().value(),
            "linear"
        );
    }
}
