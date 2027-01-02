use super::*;
use crate::rank::ipc_p2p::{PciePeerConfig, PciePeerTransport};
use crate::rank::rdma::{IbVerbsDriver, RdmaConfig, RdmaRankTransport};
use crate::rank::transport::rank_transport_from_environment;
use crate::rank::{CollectiveTransport, TcpRankSession};
use std::net::ToSocketAddrs;

impl<D> RankCommunicator<D> {
    pub fn connect<E>(
        initialize: impl FnOnce() -> Result<D, E>,
        address: impl ToSocketAddrs,
        unique_id: UniqueId,
        rank: u32,
        world_size: u32,
        timeout: Duration,
        queue_name: &'static str,
    ) -> Result<Self, E>
    where
        E: From<TopologyError> + From<NetworkError> + From<WorkError>,
    {
        let session = TcpRankSession::connect(address, unique_id, rank, world_size, timeout)?;
        Self::from_session(initialize, session, queue_name)
    }

    /// Connect and automatically upgrade the data plane to `ibverbs` GPUDirect RDMA
    /// (`CollectiveTransport::Rdma`) or intra-node IPC / NVLink P2P
    /// (`CollectiveTransport::PciePeer`) according to `RUCCL_TRANSPORT` (`auto`, `rdma`, `p2p`,
    /// `tcp_peer`, `tcp_host_staged`).
    pub fn connect_auto<E>(
        initialize: impl FnOnce() -> Result<D, E>,
        address: impl ToSocketAddrs,
        unique_id: UniqueId,
        rank: u32,
        world_size: u32,
        timeout: Duration,
        queue_name: &'static str,
    ) -> Result<Self, E>
    where
        E: From<TopologyError> + From<NetworkError> + From<WorkError>,
    {
        let session = TcpRankSession::connect(address, unique_id, rank, world_size, timeout)?;
        let requested = std::env::var("RUCCL_TRANSPORT")
            .unwrap_or_else(|_| "auto".to_owned())
            .trim()
            .to_ascii_lowercase();

        let base_tuning = CollectiveTuning::from_environment(world_size)?;
        let rails = base_tuning.p2p_rails();

        match requested.as_str() {
            "rdma" | "ibverbs" | "gpudirect_rdma" => {
                let cfg = RdmaConfig::from_environment(rails);
                let rdma = RdmaRankTransport::connect_over_control(session, unique_id, cfg)?;
                let tuning = base_tuning.with_transport(CollectiveTransport::Rdma)?;
                Self::from_transport_with_tuning(initialize, rdma, tuning, queue_name)
            }
            "p2p" | "ipc" | "ipc_p2p" | "nvlink" | "pcie_peer" => {
                let cfg = PciePeerConfig::from_environment(rails);
                let p2p = PciePeerTransport::connect_over_control(session, unique_id, cfg)?;
                let tuning = base_tuning.with_transport(CollectiveTransport::PciePeer)?;
                Self::from_transport_with_tuning(initialize, p2p, tuning, queue_name)
            }
            "auto" => {
                if IbVerbsDriver::global().is_some_and(|d| !d.list_devices().is_empty()) {
                    let cfg = RdmaConfig::from_environment(rails);
                    if let Ok(rdma) =
                        RdmaRankTransport::connect_over_control(session, unique_id, cfg)
                    {
                        let tuning = base_tuning.with_transport(CollectiveTransport::Rdma)?;
                        return Self::from_transport_with_tuning(
                            initialize, rdma, tuning, queue_name,
                        );
                    }
                    return Err(NetworkError::InvalidConfiguration(
                        "auto RDMA negotiation failed after opening control session".into(),
                    )
                    .into());
                }
                let cfg = PciePeerConfig::from_environment(rails);
                let p2p = PciePeerTransport::connect_over_control(session, unique_id, cfg)?;
                let tuning = base_tuning.with_transport(CollectiveTransport::PciePeer)?;
                Self::from_transport_with_tuning(initialize, p2p, tuning, queue_name)
            }
            _ => Self::from_session(initialize, session, queue_name),
        }
    }

    pub fn from_session<E>(
        initialize: impl FnOnce() -> Result<D, E>,
        session: TcpRankSession,
        queue_name: &'static str,
    ) -> Result<Self, E>
    where
        E: From<TopologyError> + From<NetworkError> + From<WorkError>,
    {
        let tuning = if CollectiveTuning::topology_probe_requested()? {
            let topology = session.probe_topology_from_environment()?;
            CollectiveTuning::from_environment_with_topology(topology)?
        } else {
            CollectiveTuning::from_environment(session.world_size())?
        };
        Self::from_session_with_tuning(initialize, session, tuning, queue_name)
    }

    pub fn from_session_with_tuning<E>(
        initialize: impl FnOnce() -> Result<D, E>,
        session: TcpRankSession,
        tuning: CollectiveTuning,
        queue_name: &'static str,
    ) -> Result<Self, E>
    where
        E: From<TopologyError> + From<NetworkError> + From<WorkError>,
    {
        let transport = rank_transport_from_environment(session)?;
        Self::from_transport_arc_with_tuning(initialize, transport, tuning, queue_name)
    }

    pub fn from_transport_with_tuning<T, E>(
        initialize: impl FnOnce() -> Result<D, E>,
        transport: T,
        tuning: CollectiveTuning,
        queue_name: &'static str,
    ) -> Result<Self, E>
    where
        T: RankTransport + 'static,
        E: From<TopologyError> + From<NetworkError> + From<WorkError>,
    {
        let transport = rank_transport_from_environment(transport)?;
        Self::from_transport_arc_with_tuning(initialize, transport, tuning, queue_name)
    }

    fn from_transport_arc_with_tuning<E>(
        initialize: impl FnOnce() -> Result<D, E>,
        session: Arc<dyn RankTransport>,
        tuning: CollectiveTuning,
        queue_name: &'static str,
    ) -> Result<Self, E>
    where
        E: From<TopologyError> + From<NetworkError> + From<WorkError>,
    {
        let transport = session.transport();
        if tuning.transport() != transport {
            return Err(TopologyError::TransportMismatch {
                tuning: tuning.transport(),
                communicator: transport,
            }
            .into());
        }
        if tuning.ring_order.len() != session.world_size() as usize {
            return Err(TopologyError::InvalidRing(format!(
                "contains {} ranks, expected {}",
                tuning.ring_order.len(),
                session.world_size()
            ))
            .into());
        }
        if tuning.p2p_rails() != session.p2p_rails() {
            return Err(TopologyError::P2pRailMismatch {
                tuning: tuning.p2p_rails(),
                session: session.p2p_rails(),
            }
            .into());
        }
        let execution = initialize()?;
        let async_queue = OrderedWorkQueue::new(queue_name)?;
        let collective_rail_order = Arc::<[usize]>::from(tuning.rail_order());
        Ok(Self {
            execution,
            session,
            async_queue,
            tuning: Arc::new(tuning),
            collective_rail_order,
            internal_sequence: Arc::new(AtomicU64::new(0)),
        })
    }
}
