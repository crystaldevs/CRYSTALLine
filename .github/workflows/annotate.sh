# Sourced by the install-scripts workflow's bash steps.
#
# fail TITLE [LOG]: stop the step with an error annotation saying TITLE, and
# the last lines of LOG. Annotations can be read without signing in to GitHub;
# the step's log cannot.
fail() {
    message="$1"
    if [ -n "${2:-}" ] && [ -f "$2" ]; then
        message="$message:
$(tail -n 15 "$2")"
    fi
    # An annotation is one line: % and line breaks are written as escapes.
    message=$(printf '%s' "$message" | sed 's/%/%25/g' | awk 'BEGIN{ORS="%0A"} {print}')
    echo "::error title=$RUNNER_OS::$message"
    exit 1
}
