use super::test_terminal;

#[test]
fn dormant_transcript_supports_progressive_upward_history_scroll_lock_and_fold_toggles() {
    use base64::{engine::general_purpose::STANDARD, Engine as _};

    let mut terminal = test_terminal();
    terminal.dormant = true;
    let b64_detail = STANDARD.encode("    │ $ echo hi\n    │ hi");
    let mut lines = vec![
        "\x1b[1;36mexplorers/explorer-1\x1b[0m \x1b[2m· gemini-4-neon\x1b[0m".to_string(),
        String::new(),
    ];
    for idx in 1..=750 {
        if idx == 740 {
            lines.push(format!(
                "\x1b]777;fold;42;{b64_detail}\x07  • run_command $ echo hi"
            ));
        } else {
            lines.push(format!("turn line {idx}"));
        }
    }
    lines.push("\x1b[36m● Running in background\x1b[0m".to_string());
    terminal.update_dormant_text(lines.join("\n") + "\n");

    // Initial render caps tail to 600 body entries with clean header and uniform 2-space indent (no double arrows).
    let initial = terminal.effective_dormant_text().unwrap().to_string();
    assert!(initial.contains("Scroll up to load earlier turns"));
    assert!(!initial.contains("Click to expand"));
    assert!(!initial.contains("点击展开"));
    assert!(!initial.contains('▸'));
    assert!(!initial.contains('›'));
    assert!(initial.contains("\n  • run_command $ echo hi\n"));
    assert!(!initial.contains("$ echo hi\n    │ hi"));

    // User scrolls up; live background footer removal (`next_text.len() < prev_len`) preserves scroll position.
    terminal.dormant_scroll_offset = 40;
    let without_footer = lines[..lines.len() - 1].join("\n") + "\n";
    terminal.update_dormant_text(without_footer);
    assert!(terminal.dormant_scroll_offset >= 38);

    // Expanding fold #42 reveals full `    │ ...` detail lines while keeping the summary row at 2-space indent
    // and detail body lines untagged (`None`) so clicks/double-clicks inside expanded output do not collapse it.
    assert!(terminal.toggle_dormant_fold(42));
    let expanded = terminal.effective_dormant_text().unwrap().to_string();
    assert!(!expanded.contains('▾'));
    assert!(!expanded.contains('›'));
    assert!(expanded.contains("\n  • run_command $ echo hi\n    │ $ echo hi\n    │ hi\n"));
    let fold_tagged_lines = (0..expanded.lines().count())
        .filter(|&idx| terminal.dormant_fold_id_at_line(idx) == Some(42))
        .count();
    assert_eq!(fold_tagged_lines, 1);

    // Unsigned saturating arithmetic in `update_dormant_text` handles `usize::MAX` without overflow/wraparound.
    terminal.dormant_scroll_offset = usize::MAX;
    terminal.update_dormant_text(lines.join("\n") + "\n");
    assert!(terminal.dormant_scroll_offset > usize::MAX / 2);

    // Upward scroll near top dynamically loads the remaining earlier history turns.
    assert!(terminal.maybe_expand_dormant_history(580, 590, 20));
    let full = terminal.effective_dormant_text().unwrap();
    assert!(full.contains("turn line 1\n"));
    assert!(!full.contains("Scroll up to load earlier turns"));
}
