const http = require('http');
const fs = require('fs');
const path = require('path');
const url = require('url');

const PORT = 3005;
const LOGS_DIR = path.join(__dirname, '..', 'ac-logger', 'logs');

function getLatestLogFile() {
    try {
        const files = fs.readdirSync(LOGS_DIR)
            .filter(f => f.endsWith('.jsonl'))
            .map(f => ({ name: f, time: fs.statSync(path.join(LOGS_DIR, f)).mtime.getTime() }))
            .sort((a, b) => b.time - a.time);
        return files.length > 0 ? path.join(LOGS_DIR, files[0].name) : null;
    } catch (e) {
        return null;
    }
}

const TELEMETRY_FILE = process.argv[2] || getLatestLogFile() || path.join(LOGS_DIR, 'ac_telemetry_20260512_234850.jsonl');


function getLastLines(filePath, maxLines = 1000) {
    try {
        const stats = fs.statSync(filePath);
        const fileSize = stats.size;
        const bufferSize = Math.min(fileSize, 1024 * 1024); // Read last 1MB
        const buffer = Buffer.alloc(bufferSize);
        const fd = fs.openSync(filePath, 'r');
        fs.readSync(fd, buffer, 0, bufferSize, fileSize - bufferSize);
        fs.closeSync(fd);

        const content = buffer.toString('utf8');
        const lines = content.split('\n').filter(line => line.trim().length > 0);
        return lines.slice(-maxLines).map(line => {
            try {
                return JSON.parse(line);
            } catch (e) {
                return null;
            }
        }).filter(item => item !== null);
    } catch (e) {
        console.error('Error reading telemetry file:', e);
        return [];
    }
}

const server = http.createServer((req, res) => {
    const parsedUrl = url.parse(req.url, true);
    
    // API Endpoint
    if (parsedUrl.pathname === '/api/telemetry') {
        const data = getLastLines(TELEMETRY_FILE, 500); // 500 lines should cover >10s at typical logging rates
        res.writeHead(200, { 
            'Content-Type': 'application/json',
            'Access-Control-Allow-Origin': '*'
        });
        res.end(JSON.stringify(data));
        return;
    }

    // Static File Serving
    let filePath = path.join(__dirname, 'public', parsedUrl.pathname === '/' ? 'index.html' : parsedUrl.pathname);
    const extname = path.extname(filePath);
    let contentType = 'text/html';
    
    switch (extname) {
        case '.js': contentType = 'text/javascript'; break;
        case '.css': contentType = 'text/css'; break;
        case '.json': contentType = 'application/json'; break;
        case '.png': contentType = 'image/png'; break;
        case '.jpg': contentType = 'image/jpg'; break;
    }

    fs.readFile(filePath, (error, content) => {
        if (error) {
            if (error.code === 'ENOENT') {
                res.writeHead(404);
                res.end('File not found');
            } else {
                res.writeHead(500);
                res.end('Server error: ' + error.code);
            }
        } else {
            res.writeHead(200, { 'Content-Type': contentType });
            res.end(content, 'utf-8');
        }
    });
});

server.listen(PORT, () => {
    console.log(`Dashboard server running at http://localhost:${PORT}`);
    console.log(`Watching file: ${TELEMETRY_FILE}`);
});
