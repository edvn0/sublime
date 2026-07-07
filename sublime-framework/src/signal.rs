#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Signal {
    Quit,
    CaptureScreenshot,
    CycleMsaaSamples,
}

#[derive(Default, Clone, Copy)]
pub struct Modifiers {
    pub alt: bool,
    pub ctrl: bool,
    pub shift: bool,
}

pub enum Key {
    F2,
    F3,
    F4,
}

#[derive(Default)]
pub struct SignalMapper {
    modifiers: Modifiers,
}

impl SignalMapper {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_modifiers(&mut self, modifiers: Modifiers) {
        self.modifiers = modifiers;
    }

    pub fn key_pressed(&self, key: Key) -> Option<Signal> {
        match key {
            Key::F2 => Some(Signal::CaptureScreenshot),
            Key::F3 => Some(Signal::CycleMsaaSamples),
            Key::F4 if self.modifiers.alt => Some(Signal::Quit),
            Key::F4 => None,
        }
    }

    pub fn close_requested(&self) -> Signal {
        Signal::Quit
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn given_alt_held_when_f4_pressed_then_quit() {
        let mut mapper = SignalMapper::new();
        mapper.set_modifiers(Modifiers {
            alt: true,
            ctrl: false,
            shift: false,
        });

        assert_eq!(mapper.key_pressed(Key::F4), Some(Signal::Quit));
    }

    #[test]
    fn given_no_modifiers_when_f4_pressed_then_none() {
        let mapper = SignalMapper::new();

        assert_eq!(mapper.key_pressed(Key::F4), None);
    }

    #[test]
    fn given_ctrl_only_when_f4_pressed_then_none() {
        let mut mapper = SignalMapper::new();
        mapper.set_modifiers(Modifiers {
            alt: false,
            ctrl: true,
            shift: false,
        });

        assert_eq!(mapper.key_pressed(Key::F4), None);
    }

    #[test]
    fn given_close_requested_then_quit() {
        let mapper = SignalMapper::new();

        assert_eq!(mapper.close_requested(), Signal::Quit);
    }

    #[test]
    fn given_no_modifiers_when_f2_pressed_then_capture_screenshot() {
        let mapper = SignalMapper::new();

        assert_eq!(mapper.key_pressed(Key::F2), Some(Signal::CaptureScreenshot));
    }

    #[test]
    fn given_no_modifiers_when_f3_pressed_then_cycle_msaa_samples() {
        let mapper = SignalMapper::new();

        assert_eq!(mapper.key_pressed(Key::F3), Some(Signal::CycleMsaaSamples));
    }
}
