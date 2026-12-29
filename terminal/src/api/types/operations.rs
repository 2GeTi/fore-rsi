use std::sync::LazyLock;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Operation {
    pub name: &'static str,
    pub changes_ui: bool,
    pub client_shell: bool,
}

macro_rules! define_operations {
    ($( $variant:ident($params:ty) => $name:literal, $changes_ui:literal, $client_shell:literal; )*) => {
        #[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
        #[serde(tag = "method", content = "params")]
        // Request enums are short-lived wire values; keeping variants direct preserves
        // the simple serde shape and avoids boxing churn across every caller.
        #[allow(clippy::large_enum_variant)]
        pub enum Method {
            $(#[serde(rename = $name)] $variant($params),)*
        }

        impl Method {
            pub(crate) const OPERATIONS: &'static [operations::Operation] = &[
                $(operations::Operation {
                    name: $name,
                    changes_ui: $changes_ui,
                    client_shell: $client_shell,
                },)*
            ];

            pub(crate) fn operation(&self) -> operations::Operation {
                match self {
                    $(Self::$variant(_) => operations::Operation {
                        name: $name,
                        changes_ui: $changes_ui,
                        client_shell: $client_shell,
                    },)*
                }
            }
        }
    };
}

pub(super) use define_operations;

pub(crate) fn client_shell_method_names() -> &'static [&'static str] {
    static NAMES: LazyLock<Vec<&'static str>> = LazyLock::new(|| {
        let mut names: Vec<_> = super::Method::OPERATIONS
            .iter()
            .filter(|operation| operation.client_shell)
            .map(|operation| operation.name)
            .collect();
        names.sort_unstable();
        names
    });
    &NAMES
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::super::Method;

    #[test]
    fn operation_catalog_names_are_unique_and_consistent_with_client_shell_list() {
        let names: BTreeSet<_> = Method::OPERATIONS
            .iter()
            .map(|operation| operation.name)
            .collect();
        assert_eq!(
            names.len(),
            Method::OPERATIONS.len(),
            "duplicate operation name"
        );
        for operation in Method::OPERATIONS {
            assert_eq!(
                crate::server::client_io::commands::supports_client_shell_method_name(
                    operation.name
                ),
                operation.client_shell
            );
        }
    }

    #[test]
    fn operation_ui_impact_preserves_existing_classification() {
        let expected = [
            "server.reload_config",
            "server.reload_agent_manifests",
            "notification.show",
            "command.invoke",
            "workspace.create",
            "workspace.focus",
            "workspace.rename",
            "workspace.move",
            "workspace.move_block",
            "workspace.report_metadata",
            "workspace.close",
            "tab.create",
            "tab.focus",
            "tab.rename",
            "tab.move",
            "tab.close",
            "layout.apply",
            "layout.set_split_ratio",
            "agent.rename",
            "agent.view.set",
            "agent.view.clear",
            "agent.focus",
            "agent.start",
            "agent.prompt",
            "agent.send_keys",
            "pane.split",
            "pane.ensure",
            "pane.remove",
            "pane.swap",
            "pane.move",
            "pane.zoom",
            "pane.focus_direction",
            "pane.resize",
            "pane.scroll",
            "pane.clear",
            "pane.edit_scrollback",
            "pane.focus",
            "pane.input.set",
            "pane.rename",
            "pane.report_agent",
            "pane.report_agent_session",
            "pane.report_metadata",
            "pane.clear_agent_authority",
            "pane.release_agent",
            "pane.close",
            "popup.close",
        ]
        .into_iter()
        .collect::<BTreeSet<_>>();
        let actual = Method::OPERATIONS
            .iter()
            .filter(|operation| operation.changes_ui)
            .map(|operation| operation.name)
            .collect::<BTreeSet<_>>();
        assert_eq!(actual, expected);
    }
}
