.PHONY: all dist

all: dist
	CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -trimpath -ldflags="-s -w" -o personal-website .

# go:embed cannot reach ../dist, so copy the site next to the Go source.
dist:
	rsync -a --delete --exclude .DS_Store ../dist/ dist/
