// SPDX-License-Identifier: Apache-2.0
// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <ctime>

#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include "bootstrap.h"

/* How long the whole exchange may take before it is abandoned. */
#define A2A_BOOTSTRAP_TIMEOUT_S 30

/* How long a rank waits before trying again when rank 0 is not listening yet. */
#define A2A_CONNECT_RETRY_MS 100

/* Writing to a peer that has gone away must be an error, not a fatal signal. */
#ifdef MSG_NOSIGNAL
#define A2A_SEND_FLAGS MSG_NOSIGNAL
#else
#define A2A_SEND_FLAGS 0
#endif

static time_t now_s(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec;
}

/* A timed-out socket call reports EAGAIN; say what actually happened. */
static int io_error(void)
{
	if (errno == EAGAIN || errno == EWOULDBLOCK)
		return -ETIMEDOUT;
	return -errno;
}

/* Bound every later send and receive on this socket, so a silent peer cannot stall us. */
static int set_io_timeout(int fd)
{
	struct timeval tv;

	tv.tv_sec = A2A_BOOTSTRAP_TIMEOUT_S;
	tv.tv_usec = 0;
	if (setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) != 0 ||
	    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv)) != 0)
		return -errno;
#ifdef SO_NOSIGPIPE
	int on = 1;

	if (setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof(on)) != 0)
		return -errno;
#endif
	return 0;
}

/* TCP may deliver or accept fewer bytes than asked for, so loop until all are through. */
static int send_all(int fd, const void *buf, size_t len)
{
	const char *p = (const char *)buf;

	while (len > 0) {
		ssize_t n = send(fd, p, len, A2A_SEND_FLAGS);

		if (n < 0) {
			if (errno == EINTR)
				continue;
			return io_error();
		}
		p += n;
		len -= (size_t)n;
	}
	return 0;
}

static int recv_all(int fd, void *buf, size_t len)
{
	char *p = (char *)buf;

	while (len > 0) {
		ssize_t n = recv(fd, p, len, 0);

		if (n < 0) {
			if (errno == EINTR)
				continue;
			return io_error();
		}
		if (n == 0)
			return -ECONNRESET;
		p += n;
		len -= (size_t)n;
	}
	return 0;
}

/*
 * Rank 0: collect one record from every other rank, then send each of them the
 * complete array. A record says which rank it is from, so ranks may connect in
 * any order.
 */
static int gather_as_root(uint32_t nranks, uint16_t port, const struct peer_info *mine,
			  struct peer_info *all)
{
	int fds[A2A_MAX_RANKS];
	struct sockaddr_in addr;
	time_t deadline = now_s() + A2A_BOOTSTRAP_TIMEOUT_S;
	int on = 1;
	int ret = 0;
	int lfd;

	for (uint32_t i = 0; i < nranks; i++)
		fds[i] = -1;
	all[0] = *mine;

	lfd = socket(AF_INET, SOCK_STREAM, 0);
	if (lfd < 0)
		return -errno;

	memset(&addr, 0, sizeof(addr));
	addr.sin_family = AF_INET;
	addr.sin_addr.s_addr = htonl(INADDR_ANY);
	addr.sin_port = htons(port);
	if (setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on)) != 0 ||
	    bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) != 0 ||
	    listen(lfd, (int)nranks) != 0) {
		ret = -errno;
		goto out;
	}

	for (uint32_t got = 1; got < nranks; got++) {
		struct peer_info info;
		struct pollfd pfd;
		time_t left = deadline - now_s();
		int fd;

		pfd.fd = lfd;
		pfd.events = POLLIN;
		pfd.revents = 0;
		if (left <= 0 || poll(&pfd, 1, (int)left * 1000) <= 0) {
			ret = -ETIMEDOUT;
			goto out;
		}

		fd = accept(lfd, NULL, NULL);
		if (fd < 0) {
			ret = -errno;
			goto out;
		}

		ret = set_io_timeout(fd);
		if (ret == 0)
			ret = recv_all(fd, &info, sizeof(info));
		/* Rank 0 is us, and each other rank may report exactly once. */
		if (ret == 0 && (info.rank == 0 || info.rank >= nranks || fds[info.rank] >= 0))
			ret = -EPROTO;
		if (ret != 0) {
			close(fd);
			goto out;
		}

		fds[info.rank] = fd;
		all[info.rank] = info;
	}

	for (uint32_t i = 1; i < nranks && ret == 0; i++)
		ret = send_all(fds[i], all, (size_t)nranks * sizeof(*all));

out:
	for (uint32_t i = 0; i < nranks; i++) {
		if (fds[i] >= 0)
			close(fds[i]);
	}
	close(lfd);
	return ret;
}

/*
 * Connect to rank 0. Ranks start in no particular order, so rank 0 may not be
 * listening yet; keep trying until the deadline.
 */
static int connect_to_root(const char *root_host, uint16_t port)
{
	struct addrinfo hints;
	struct addrinfo *res = NULL;
	time_t deadline = now_s() + A2A_BOOTSTRAP_TIMEOUT_S;
	char service[8];
	int fd = -1;

	memset(&hints, 0, sizeof(hints));
	hints.ai_family = AF_UNSPEC;
	hints.ai_socktype = SOCK_STREAM;
	snprintf(service, sizeof(service), "%u", (unsigned)port);
	if (getaddrinfo(root_host, service, &hints, &res) != 0)
		return -EHOSTUNREACH;

	for (;;) {
		int err = ETIMEDOUT;

		for (struct addrinfo *ai = res; ai; ai = ai->ai_next) {
			fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
			if (fd < 0) {
				err = errno;
				continue;
			}
			if (connect(fd, ai->ai_addr, ai->ai_addrlen) == 0) {
				freeaddrinfo(res);
				return fd;
			}
			err = errno;
			close(fd);
		}

		if (err != ECONNREFUSED || now_s() >= deadline) {
			freeaddrinfo(res);
			return err == ECONNREFUSED ? -ETIMEDOUT : -err;
		}
		usleep(A2A_CONNECT_RETRY_MS * 1000);
	}
}

/* Every other rank: send our record to rank 0, then wait for the complete array. */
static int gather_as_peer(uint32_t rank, uint32_t nranks, const char *root_host, uint16_t port,
			  const struct peer_info *mine, struct peer_info *all)
{
	int fd = connect_to_root(root_host, port);
	int ret;

	if (fd < 0)
		return fd;

	ret = set_io_timeout(fd);
	if (ret == 0)
		ret = send_all(fd, mine, sizeof(*mine));
	if (ret == 0)
		ret = recv_all(fd, all, (size_t)nranks * sizeof(*all));
	/* What came back in our own position must be what we sent. */
	if (ret == 0 && memcmp(&all[rank], mine, sizeof(*mine)) != 0)
		ret = -EPROTO;

	close(fd);
	return ret;
}

int a2a_allgather(uint32_t rank, uint32_t nranks, const char *root_host, uint16_t port,
		  const struct peer_info *mine, struct peer_info *all)
{
	if (!mine || !all || nranks == 0 || nranks > A2A_MAX_RANKS || rank >= nranks ||
	    mine->rank != rank)
		return -EINVAL;

	if (rank == 0)
		return gather_as_root(nranks, port, mine, all);

	if (!root_host)
		return -EINVAL;
	return gather_as_peer(rank, nranks, root_host, port, mine, all);
}
