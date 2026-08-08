const themeToggle = document.getElementById('toggleTheme');
const root = document.documentElement;

function setTheme(theme) {
    document.body.className = theme === 'light' ? 'theme-light' : 'theme-dark';
}

if (themeToggle) {
    themeToggle.addEventListener('click', () => {
        const current = document.body.classList.contains('theme-light') ? 'light' : 'dark';
        setTheme(current === 'light' ? 'dark' : 'light');
    });
}

function startCamera() {
    const image = document.getElementById('webcamStream');
    if (image) {
        image.src = '/video_feed?timestamp=' + new Date().getTime();
    }
}

function stopCamera() {
    const image = document.getElementById('webcamStream');
    if (image) {
        image.src = '';
    }
}
