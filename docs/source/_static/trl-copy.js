// Copy buttons on the docs home page
document.addEventListener('click', function (e) {
  var b = e.target.closest('.trl-copy');
  if (!b || !navigator.clipboard) return;
  navigator.clipboard.writeText(b.getAttribute('data-copy')).then(function () {
    var t = b.textContent; b.textContent = 'Copied'; setTimeout(function () { b.textContent = t; }, 1600);
  });
});
