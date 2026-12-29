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

    // Live step increments and EN/ZH header suffix toggles keep scroll offset, expanded history,
    // and expanded fold state intact because member identity on line 0 is unchanged.
    terminal.dormant_scroll_offset = 120;
    let mut stepped_en = lines.clone();
    stepped_en[0] =
        "\x1b[1;36mexplorers/explorer-1\x1b[0m  \x1b[2mgemini-4-neon · 12 steps\x1b[0m".to_string();
    stepped_en.insert(stepped_en.len() - 1, "turn line 751".to_string());
    terminal.update_dormant_text(stepped_en.join("\n") + "\n");
    assert_eq!(terminal.dormant_scroll_offset, 121);
    let after_step = terminal.effective_dormant_text().unwrap();
    assert!(after_step.contains("12 steps"));
    assert!(after_step.contains("turn line 1\n"));
    assert!(!after_step.contains("Scroll up to load earlier turns"));
    assert!(after_step.contains("    │ $ echo hi\n    │ hi\n"));

    let mut stepped_zh = stepped_en.clone();
    stepped_zh[0] =
        "\x1b[1;36mexplorers/explorer-1\x1b[0m  \x1b[2mgemini-4-neon · 13 步\x1b[0m".to_string();
    terminal.update_dormant_text(stepped_zh.join("\n") + "\n");
    assert_eq!(terminal.dormant_scroll_offset, 121);
    let after_lang_toggle = terminal.effective_dormant_text().unwrap();
    assert!(after_lang_toggle.contains("13 步"));
    assert!(after_lang_toggle.contains("turn line 1\n"));
    assert!(after_lang_toggle.contains("    │ $ echo hi\n    │ hi\n"));

    // Switching to a different member still resets scroll offset, history cap, and expanded folds.
    let mut other_member = stepped_en.clone();
    other_member[0] =
        "\x1b[1;36mexplorers/explorer-2\x1b[0m  \x1b[2mgemini-4-neon · 12 steps\x1b[0m".to_string();
    terminal.update_dormant_text(other_member.join("\n") + "\n");
    assert_eq!(terminal.dormant_scroll_offset, 0);
    let switched = terminal.effective_dormant_text().unwrap();
    assert!(switched.contains("Scroll up to load earlier turns"));
    assert!(!switched.contains("turn line 1\n"));
    assert!(!switched.contains("    │ $ echo hi\n    │ hi\n"));
}
