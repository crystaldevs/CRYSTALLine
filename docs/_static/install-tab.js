// Show a visitor on Windows the Windows install line first. The tabs share
// their choice across pages and visits (sphinx-design's :sync:, kept in
// localStorage), so a choice already made is kept as it is.
document.addEventListener("DOMContentLoaded", function () {
  if (!/Windows/i.test(navigator.userAgent)) return;
  try {
    if (localStorage.getItem("sphinx-design-tab-id-tab")) return;
  } catch (e) { /* storage off: choose as on a first visit */ }
  var label = document.querySelector('label.sd-tab-label[data-sync-id="windows"]');
  if (!label) return;
  label.click();
  // The click leaves the radio focused, which draws a focus ring around a
  // tab nobody has tabbed to.
  if (document.activeElement) document.activeElement.blur();
});
