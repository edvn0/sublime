use crate::Signal;

#[derive(Debug, PartialEq, Eq)]
pub struct ReplayError {
    pub line_number: usize,
    pub line: String,
}

pub fn parse_replay_script(contents: &str) -> Result<Vec<Signal>, ReplayError> {
    contents
        .lines()
        .enumerate()
        .filter_map(|(idx, line)| {
            let trimmed = line.trim();
            (!trimmed.is_empty() && !trimmed.starts_with('#')).then_some((idx, trimmed))
        })
        .map(|(idx, trimmed)| match trimmed {
            "QUIT" => Ok(Signal::Quit),
            "CYCLE_MSAA" => Ok(Signal::CycleMsaaSamples),
            _ => Err(ReplayError {
                line_number: idx + 1,
                line: trimmed.to_string(),
            }),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn given_quit_line_when_parsed_then_returns_quit_signal() {
        let result = parse_replay_script("QUIT");

        assert_eq!(result, Ok(vec![Signal::Quit]));
    }

    #[test]
    fn given_blank_and_comment_lines_when_parsed_then_they_are_ignored() {
        let result = parse_replay_script("\n# a comment\n   \nQUIT\n# trailing comment\n");

        assert_eq!(result, Ok(vec![Signal::Quit]));
    }

    #[test]
    fn given_unknown_line_when_parsed_then_returns_error_with_line_number() {
        let result = parse_replay_script("QUIT\nBOGUS\n");

        assert_eq!(
            result,
            Err(ReplayError {
                line_number: 2,
                line: "BOGUS".to_string(),
            })
        );
    }
}
